"""Fit error predictors and set thresholds using disjoint APTOS groups."""

import hashlib

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.selective import (
    features,
    fit_error,
    thresholds,
    uncertainty,
)
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = controls.OUTPUT.parent / "selective"


def split(y, groups):
    if len(np.unique(groups)) != len(y) or len(groups) != len(y):
        raise ValueError("Require unique primary validation groups")
    fit, cal = train_test_split(
        np.arange(len(y)), test_size=0.5, random_state=10, stratify=y
    )
    return np.sort(fit), np.sort(cal)


def orders(method):
    return (None,) if method == "static" else online.ORDERS


def predictions(heads, inputs, stats, method):
    for order in orders(method):
        yield np.stack(
            [online.stream(h, inputs, stats, method, order) for h, _ in heads]
        )


def combine(batches):
    ps, xs = zip(*(features(batch) for batch in batches), strict=True)
    return np.vstack(ps), np.vstack(xs)


def learn(fitting, y, calibration):
    p, x = combine(fitting)
    repeats = len(p) // len(y)
    wrong = p.argmax(1) != np.tile(y, repeats)
    model = fit_error(x, wrong, repeats)
    _, z = combine(calibration)
    scores = uncertainty(z, model)
    limits = {k: thresholds(s) for k, s in scores.items()}
    coverage = {
        k: {level: float(np.mean(scores[k] < v)) for level, v in cuts.items()}
        for k, cuts in limits.items()
    }
    return {
        "model": model,
        "fit_error": float(wrong.mean()),
        "limits": limits,
        "coverage": coverage,
    }


def calibrate():
    torch.set_num_threads(1)
    frames, digest = partitions()
    val = frames["val"]
    y = val.diagnosis.to_numpy()
    groups = val.group_id.to_numpy()
    fit, cal = split(y, groups)
    if set(groups) & set(frames["train"].group_id):
        raise ValueError("Development groups overlap model training")
    data = {}
    for name, record, config, train, x, basis in controls.sources(frames, digest):
        heads = controls.restore_heads(name, record, config, train, x, basis, y)
        stats = controls.moments(train)
        alias = controls.SINGLE.get(name, name)
        data[alias] = {
            method: learn(
                predictions(heads, x[fit], stats, method),
                y[fit],
                predictions(heads, x[cal], stats, method),
            )
            for method in online.METHODS
        }
        print(alias, "locked", flush=True)
    if set(data) != set(controls.MODELS):
        raise ValueError("Missing models")
    return {
        "split_sha256": digest,
        "seeds": list(SEEDS),
        "orders": list(online.ORDERS),
        "groups": {
            k: {
                "grades": np.bincount(y[ix], minlength=5).tolist(),
                "sha256": hashlib.sha256("\n".join(groups[ix]).encode()).hexdigest(),
            }
            for k, ix in (("fit", fit), ("calibration", cal))
        },
        "methods": data,
    }


if __name__ == "__main__":
    save_result("locks.json", calibrate(), directory=OUTPUT)
