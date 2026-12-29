"""Eye and patient outcomes with paired sampling of complete patients."""

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score


def grade_metrics(y, pred):
    if (
        y.shape != pred.shape
        or y.ndim != 1
        or not len(y)
        or not np.isin([y, pred], range(5)).all()
    ):
        raise ValueError("Expected matched five-level grades")
    misses = int(((y >= 3) & (pred < 3)).sum())
    return {
        "mae": float(np.abs(y - pred).mean()),
        "error": float((y != pred).mean()),
        "macro_f1": float(
            f1_score(y, pred, labels=range(5), average="macro", zero_division=0)
        ),
        "qwk": float(cohen_kappa_score(y, pred, labels=range(5), weights="quadratic"))
        if np.unique(y).size > 1
        else None,
        "misses": misses,
        "overcalls": int(((y < 3) & (pred >= 3)).sum()),
        "cost": float(((y != pred).sum() + 4 * misses) / len(y)),
    }


def evaluate(y, eyes, patient=None):
    if y.ndim != 2 or y.shape[1] != 2 or y.shape != eyes.shape:
        raise ValueError("Expected complete pairs of eyes")
    target = y.max(1)
    maximum = eyes.max(1)
    if patient is None:
        patient = maximum
    result = {
        "inconsistent": int((maximum != patient).sum()),
        "boundary_disagreement": int(((maximum >= 3) != (patient >= 3)).sum()),
    }
    result.update(
        {"eye_" + k: v for k, v in grade_metrics(y.ravel(), eyes.ravel()).items()}
    )
    result.update(
        {"patient_" + k: v for k, v in grade_metrics(target, patient).items()}
    )
    losses = np.stack([np.abs(y - eyes).mean(1), np.abs(target - patient)])
    return result, losses


def paired(new, reference, draws=2000):
    if (
        new.shape != reference.shape
        or new.ndim != 3
        or new.shape[:2] != (5, 2)
        or new.shape[2] < 2
        or not np.isfinite([new, reference]).all()
        or draws < 1
    ):
        raise ValueError("Expected five seeds by two outcomes by patient")
    change = new - reference
    n = change.shape[2]
    ix = np.random.default_rng(42).integers(n, size=(draws, n))
    # Sum half-grade eye losses before division so cancellations stay exact.
    boot = change.sum(0)[:, ix].sum(2) / (len(change) * n)
    return {
        key: {
            "delta": float(change[:, i].mean()),
            "per_seed": change[:, i].mean(1).tolist(),
            "ci95": np.quantile(boot[i], [0.025, 0.975]).tolist(),
            "draws": draws,
        }
        for i, key in enumerate(("eye_mae", "patient_mae"))
    }


def route(eye, patient, other_eye, other_patient, rule):
    from modules.diabetic_retinopathy.evaluation.matched_referral import accept

    pred = patient.argmax(1)
    score = 1 - patient.max(1)
    if rule == "direct":
        score += 4 * (pred < 3) * patient[:, 3:].sum(1)
    elif rule != "confidence":
        raise ValueError("Unknown score")
    keep = accept(score)
    return (
        np.where(keep[:, None], eye.argmax(2), other_eye.argmax(2)),
        np.where(keep, pred, other_patient.argmax(1)),
        int((~keep).sum()),
    )
