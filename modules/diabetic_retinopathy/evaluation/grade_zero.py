"""Patient-level grade-zero outcomes and source-only decision sensitivity."""

import numpy as np
from sklearn.metrics import roc_auc_score

from modules.diabetic_retinopathy.training import risk_defer as risk

GRID = (1, 2, 4, 8, 16, 32)
LIMIT = 0.02
MEASURES = (
    "zero_recall",
    "zero_to_severe",
    "false_zero",
    "severe_miss_rate",
    "patient_cost",
)


def validate(y):
    if (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or not ((0 <= y) & (y < 5)).all()
        or not (y == 0).any()
        or not (y >= 3).any()
        or not ((y > 0) & (y < 3)).any()
    ):
        raise ValueError("Need valid grades and all severity bands")


def decision(p, factor=1, guard=True):
    if (
        p.ndim != 2
        or p.shape[1] != 5
        or not np.allclose(p.sum(1), 1)
        or not (p >= 0).all()
        or factor not in GRID
    ):
        raise ValueError("Invalid grade probabilities or multiplier")
    original = p.argmax(1)
    promote = p[:, 0] * factor >= p[:, 1:].max(1)
    if guard:
        promote &= original < 3
    return np.where(promote, 0, original)


def terms(y, pred):
    return np.column_stack(
        (
            (y == 0) & (pred == 0),
            (y == 0) & (pred >= 3),
            (y > 0) & (pred == 0),
            (y >= 3) & (pred < 3),
            risk.losses(y, pred)[:, 0],
        )
    ).astype(float)


def denominators(y):
    validate(y)
    n0 = (y == 0).sum()
    return np.array([n0, n0, len(y) - n0, (y >= 3).sum(), len(y)])


def profile(y, a, b, weights):
    """Expected confusion counts for either a fixed queue or uniform assignment."""
    validate(y)
    if (
        any(t.shape != y.shape for t in (a, b, weights))
        or not ((weights >= 0) & (weights <= 1)).all()
    ):
        raise ValueError("Mismatched queue")

    def counts(pred, w):
        if pred.dtype.kind not in "iu" or not ((pred >= 0) & (pred < 5)).all():
            raise ValueError("Invalid grade")
        return np.bincount(y * 5 + pred, weights=w, minlength=25).reshape(5, 5)

    w = weights.astype(float)
    matrix = counts(a, 1 - w) + counts(b, w)
    n = matrix.sum(1)
    error = n - matrix.diagonal()
    active = n > 0
    conditional = error[active] / n[active]
    miss = matrix[3:, :3].sum()
    return {
        "confusion": matrix.tolist(),
        "zero_recall": float(matrix[0, 0] / n[0]),
        "zero_to_severe": float(matrix[0, 3:].sum() / n[0]),
        "false_zero": float(matrix[1:, 0].sum() / n[1:].sum()),
        "severe_to_zero": float(matrix[3:, 0].sum() / n[3:].sum()),
        "severe_miss_rate": float(miss / n[3:].sum()),
        "patient_cost": float((error.sum() + 4 * miss) / len(y)),
        "patient_error": float(error.sum() / len(y)),
        "macro_recall": float(1 - conditional.mean()),
        "zero_error_share": float(error[0] / error.sum()) if error.sum() else None,
        "balanced_zero_share": float(conditional[0] / conditional.sum())
        if conditional.sum()
        else None,
        "zero_rescued": float(w[(y == 0) & (a != 0) & (b == 0)].sum()),
        "zero_lost": float(w[(y == 0) & (a == 0) & (b != 0)].sum()),
        "zero_referred": float(w[y == 0].sum()),
    }


def ranking(y, eyes, p):
    validate(y)
    pred = decision(p)
    z = y == 0
    wrong = z & (pred != 0)
    both = (eyes.argmax(2) == 0).all(1)
    margin = np.log(np.maximum(p[:, 0], 1e-300)) - np.log(
        np.maximum(p[:, 1:].max(1), 1e-300)
    )
    rank = (p[:, 1:] > p[:, 0, None]).sum(1)
    return {
        "auc": float(roc_auc_score(z, margin)),
        "auc_12": float(roc_auc_score(z[y < 3], margin[y < 3])),
        "auc_34": float(roc_auc_score(z[z | (y >= 3)], margin[z | (y >= 3)])),
        "zero_median_margin": float(np.median(margin[z])),
        "zero_second": float((rank[z] == 1).mean()),
        "zero_last": float((rank[z] == 4).mean()),
        "both_eyes_zero": float(both[z].mean()),
        "patient_wrong_eyes_zero": float((wrong & both).sum() / z.sum()),
        "patient_wrong_eye_warning": float((wrong & ~both).sum() / z.sum()),
    }


def average(rows):
    if not rows:
        raise ValueError("Missing observations")
    return {
        k: None
        if any(row[k] is None for row in rows)
        else np.mean([row[k] for row in rows], axis=0).tolist()
        for k in rows[0]
    }


def sweep(y, a, b, sent, guard):
    return {
        str(f): profile(y, decision(a, f, guard), decision(b, f, guard), sent)
        for f in GRID
    }


def select(rows):
    grid = {str(f): average([r[str(f)] for r in rows]) for f in GRID}
    limit = grid["1"]["false_zero"] + LIMIT
    selected = max(
        (f for f in GRID if grid[str(f)]["false_zero"] <= limit + 1e-12),
        key=lambda f: (round(grid[str(f)]["macro_recall"], 12), -f),
    )
    return {"grid": grid, "limit": limit, "factor": selected}
