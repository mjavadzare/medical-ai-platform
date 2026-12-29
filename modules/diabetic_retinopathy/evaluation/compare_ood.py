"""Restore the five-head teacher and score separate OOD and grading tasks."""

import json

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, f1_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import fit_conformal, ood, ood_data
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.selective import risk_curve, thresholds
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.multisource_data import second
from modules.diabetic_retinopathy.training.train_grl import save_result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source():
    frames, digest = ood_data.partitions()
    extra = second()
    val = frames["val"]
    if set(val.group_id) & set(frames["train"].group_id):
        raise ValueError("Training overlap")
    lock = read(fit_conformal.OUTPUT / "locks.json")
    if lock["split_sha256"] != digest or lock["seeds"] != list(multi.SEEDS):
        raise ValueError("Changed source manifest")
    grades = val.diagnosis.to_numpy()
    test, cal = fit_conformal.verify_groups(
        grades, val.group_id.to_numpy(), lock["groups"]
    )
    y = torch.cat(
        [torch.tensor(frames["train"].diagnosis.to_numpy()).long(), extra["y"]]
    )
    key, train, validation = multi.inputs(frames, digest, "dinov3_cls", extra)
    spec = {
        "aptos": key,
        "idrid": extra["audit"]["all_rgb_sha256"],
        "encoder": "dinov3_cls",
    }
    heads = [
        multi.restore(controls.PRIMARY, seed, spec, train.size(1)).requires_grad_(False)
        for seed in multi.SEEDS
    ]
    _, small, small_val = multi.inputs(frames, digest, "convnextv2", extra)
    return (
        digest,
        heads,
        y,
        {"train": train, "aptos": validation[test], "cal": validation[cal]},
        {"train": small, "aptos": small_val[test], "cal": small_val[cal]},
        {"aptos": grades[test], "cal": grades[cal]},
    )


def study():
    digest, heads, y, big, small, grades = source()
    audit = {"split": digest, "images": {}}
    for name, n in (("xray", 128), ("blur", 280), ("ungradable", 60)):
        big[name], fingerprint = ood_data.load(name, "dinov3", digest, n)
        small[name], other = ood_data.load(name, "convnextv2", digest, n)
        if fingerprint != other:
            raise ValueError("Mismatched probe")
        audit["images"][name] = fingerprint
    previous = controls.historical()
    for site in ood_data.targets.TARGETS:
        info, x, labels, _, mask = ood_data.targets.load(site)
        if info != previous["targets"][site]["audit"]:
            raise ValueError("Changed target")
        grades[site] = labels[mask]
        big[site] = x["dinov3_cls"][mask]
        small[site], audit["images"][site] = ood_data.load(
            site, "convnextv2", digest, int(mask.sum())
        )
    audit["n"] = {k: len(v) for k, v in big.items()}
    return audit, heads, y, big, small, grades


def grading(y, p, score, cut, teacher, teacher_cut):
    pred = p.argmax(1)
    wrong = pred != y
    keep = score < cut
    same = (teacher < teacher_cut) == keep
    severe = y >= 3
    return {
        "macro_f1": float(
            f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)
        ),
        "qwk": float(
            cohen_kappa_score(y, pred, labels=np.arange(5), weights="quadratic")
        ),
        "brier": float(np.square(p - np.eye(5)[y]).sum(1).mean()),
        "aurc": float(risk_curve(wrong, score).mean()),
        "uncertainty_mae": float(np.abs(score - teacher).mean()),
        "agreement": float(same.mean()),
        "retention": float(keep.mean()),
        "risk": float(wrong[keep].mean()) if keep.any() else None,
        "severe_misses": int((keep & severe & (pred < 3)).sum()),
        "severe": int(severe.sum()),
    }


def classification(grades, probs, scores, teacher):
    cut = thresholds(scores["cal"])["80"]
    ref = thresholds(teacher["cal"])["80"]
    return {
        name: grading(y, probs[name], scores[name], cut, teacher[name], ref)
        for name, y in grades.items()
        if name != "cal"
    }


def teacher_scores(heads, y, big, grades):
    distances = ood.Distances(big["train"].numpy(), y.numpy())
    scores, probs = {}, {}
    for name, x in big.items():
        if name == "train":
            continue
        logits = torch.stack([head(x) for head in heads]).double().numpy()
        probs[name], scores[name] = ood.prediction(logits)
        scores[name].update(distances(x.numpy()))
    uncertainty = {k: v["confidence"] for k, v in scores.items()}
    result = {
        "detection": ood.benchmark(scores),
        "grading": classification(grades, probs, uncertainty, uncertainty),
    }
    # Reproduce the prior screened confidence policy on both external cohorts.
    prior = read(fit_conformal.OUTPUT / "comparison.json")
    for site in ood_data.targets.TARGETS:
        old = prior["targets"][site]["screened"]["previous"]["confidence"]
        new = result["grading"][site]
        if new["retention"] != old["coverage"] or new["risk"] != old["risk"]:
            raise ValueError("Historical teacher replay failed")
    return result, uncertainty


def run():
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        audit, heads, y, big, _, grades = study()
        result, _ = teacher_scores(heads, y, big, grades)
        save_result(
            "teacher.json", dict(audit=audit, **result), directory=ood_data.OUTPUT
        )
        for name, rows in result["detection"].items():
            print(name, rows["knn"], flush=True)


if __name__ == "__main__":
    run()
