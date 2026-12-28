"""Lock static prediction sets and referral rules using only APTOS validation."""

import hashlib
import json

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import fit_selective as prior
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.selective import features, uncertainty
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = prior.OUTPUT.parent / "conformal"


def verify_groups(y, groups, locked):
    fit, cal = prior.split(y, groups)
    for name, ix in (("fit", fit), ("calibration", cal)):
        if (
            hashlib.sha256("\n".join(groups[ix]).encode()).hexdigest()
            != locked[name]["sha256"]
            or np.bincount(y[ix], minlength=5).tolist() != locked[name]["grades"]
        ):
            raise ValueError("Changed calibration groups")
    return fit, cal


def lock(fit_members, cal_members, y, old):
    _, x = features(fit_members)
    p, z = features(cal_members)
    fit = uncertainty(x, old["model"])
    cal = uncertainty(z, old["model"])
    if len(p) != len(y) or not np.isin(y, np.arange(5)).all():
        raise ValueError("Mismatched grades")
    limits = cp.set_limits(p, y)
    hit = {}
    for method, s in cp.scores(p).items():
        hit[method] = {}
        for level, limit in limits[method].items():
            sets = s <= limit
            hit[method][level] = {
                "hits": int(sets[np.arange(len(y)), y].sum()),
                "size": float(sets.sum(1).mean()),
            }
    return {
        "sets": limits,
        "calibration_sets": hit,
        "risk": {
            name: cp.certify(fit[name], cal[name], y != p.argmax(1))
            for name in cp.RULES
        },
        "severe": cp.severe_limits(p, y),
        "previous": {name: old["limits"][name]["80"] for name in cp.RULES},
        "error_model": old["model"],
    }


def calibrate():
    torch.set_num_threads(1)
    frames, digest = partitions()
    previous = json.loads((prior.OUTPUT / "locks.json").read_text(encoding="utf-8"))
    if previous["split_sha256"] != digest or previous["seeds"] != list(SEEDS):
        raise ValueError("Unexpected selective benchmark")
    val = frames["val"]
    y = val.diagnosis.to_numpy()
    if set(val.group_id) & set(frames["train"].group_id):
        raise ValueError("Calibration overlaps training")
    fit, cal = verify_groups(y, val.group_id.to_numpy(), previous["groups"])
    methods = {}
    for name, record, config, train, x, basis in controls.sources(frames, digest):
        heads = controls.restore_heads(name, record, config, train, x, basis, y)
        stats = controls.moments(train)
        model = controls.SINGLE.get(name, name)
        fitting = next(prior.predictions(heads, x[fit], stats, "static"))
        validation = next(prior.predictions(heads, x[cal], stats, "static"))
        old = previous["methods"][model]["static"]
        if prior.learn([fitting], y[fit], [validation]) != old:
            raise ValueError("Changed APTOS selector")
        methods[model] = lock(fitting, validation, y[cal], old)
        print(model, "locked", flush=True)
    if set(methods) != set(controls.MODELS):
        raise ValueError("Incomplete model replay")
    return {
        "split_sha256": digest,
        "groups": previous["groups"],
        "seeds": list(SEEDS),
        "delta": cp.DELTA,
        "family": cp.GRID * len(cp.RULES),
        "methods": methods,
    }


if __name__ == "__main__":
    save_result("locks.json", calibrate(), directory=OUTPUT)
