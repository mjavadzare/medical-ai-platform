"""Measure independent eye and patient decisions before and after delegation."""

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import multiview_metrics as metrics
from modules.diabetic_retinopathy.training import hierarchy

OUTCOMES = (
    "boundary_disagreement",
    "inconsistent",
    "patient_mae",
    "eye_mae",
    "patient_misses",
    "patient_overcalls",
    "patient_cost",
    "patient_error",
)


def priority(p, rule):
    score = 1 - p.max(1)
    if rule == "direct":
        score += 4 * (p.argmax(1) < 3) * p[:, 3:].sum(1)
    elif rule != "confidence":
        raise ValueError("Unknown priority")
    return score


def decisions(eyes, patient, decode="raw"):
    e = eyes.argmax(2)
    if decode == "raw":
        return e, patient.argmax(1)
    if decode == "max":
        return e, e.max(1)
    if decode == "map":
        # All probabilities come from double-precision softmax.
        a, b = hierarchy.decode(
            torch.from_numpy(eyes).log(), torch.from_numpy(patient).log()
        )
        return a.numpy(), b.numpy()
    raise ValueError("Unknown decoding")


def losses(y, e, p):
    """Column means are rates or average grades. Counts use 100 patients."""
    target = y.max(1)
    maximum = e.max(1)
    miss = (target >= 3) & (p < 3)
    err = p != target
    return np.column_stack(
        (
            ((maximum >= 3) != (p >= 3)),
            maximum != p,
            np.abs(p - target),
            np.abs(y - e).mean(1),
            miss,
            (target < 3) & (p >= 3),
            err + 4 * miss,
            err,
        )
    )


def measure(y, e, p):
    row, _ = metrics.evaluate(y, e, p)
    severe = y.max(1) >= 3
    conflict = (e.max(1) >= 3) != (p >= 3)
    different = y[:, 0] != y[:, 1]
    row.update(
        boundary_patient_correct=int((conflict & ((p >= 3) == severe)).sum()),
        both_wrong_boundary=int((~conflict & ((p >= 3) != severe)).sum()),
        discordant_mae=float(np.abs(p[different] - y[different].max(1)).mean())
        if different.any()
        else None,
        discordant_misses=int((different & severe & (p < 3)).sum()),
        discordant_conflicts=int((different & conflict).sum()),
    )
    return row


def paired(new, prior, draws=2000):
    """Each trial holds seed × patient priorities and both models' per-case losses."""
    n = new[0].shape[1]
    for score, a, b in (new, prior):
        if (
            n < 2
            or draws < 1
            or score.shape != (5, n)
            or a.shape != (5, n, len(OUTCOMES))
            or b.shape != a.shape
            or not all(np.isfinite(v).all() for v in (score, a, b))
        ):
            raise ValueError("Invalid paired inputs")

    def estimate(trial, ix):
        score, a, b = trial
        # Count repeated patient copies separately and rerank within each draw.
        order = np.argsort(score[:, ix], axis=2, kind="stable")
        delegated = np.take_along_axis(
            np.broadcast_to(ix, order.shape), order[:, :, n * 4 // 5 :], axis=2
        )
        delta = (b - a)[np.arange(5)[:, None, None], delegated].sum(2)
        return (a[:, ix].sum(2) + delta) / n

    ix = np.arange(n)[None]
    point = (estimate(new, ix) - estimate(prior, ix))[:, 0]
    rng = np.random.default_rng(42)
    boot = []
    for i in range(0, draws, 64):
        ix = np.sort(rng.integers(n, size=(min(64, draws - i), n)), axis=1)
        boot.append((estimate(new, ix) - estimate(prior, ix)).mean(0))
    ci = np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0)
    return {
        key: {
            "delta": float(point[:, j].mean()),
            "per_seed": point[:, j].tolist(),
            "ci95": ci[:, j].tolist(),
            "draws": draws,
        }
        for j, key in enumerate(OUTCOMES)
    }
