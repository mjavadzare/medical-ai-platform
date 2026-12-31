"""One-sided simultaneous limits for one fixed patient-wise severe-case policy."""

import numpy as np
from scipy.stats import binom

from modules.diabetic_retinopathy.evaluation.conformal import upper

LIMITS = {"zero": 0.05, "miss": 0.20, "added": 0.01}
ALPHA = 0.05 / len(LIMITS)


def maximum_errors(n, limit, alpha=ALPHA):
    """Invert the exact lower tail. None means even zero errors would fail."""
    if n <= 0 or not 0 < limit < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid population or risk limit")
    k = int(binom.ppf(alpha, n, limit))
    if binom.cdf(k, n, limit) > alpha:
        k -= 1
    return k if k >= 0 else None


def events(y, pred, baseline):
    if len(y) == 0 or any(
        a.shape != (len(y),)
        or a.dtype.kind not in "iu"
        or not np.isin(a, range(5)).all()
        for a in (y, pred, baseline)
    ):
        raise ValueError("Expected one grade for each patient")
    severe = y >= 3
    return {
        "n": int(severe.sum()),
        "zero": int(((pred == 0) & severe).sum()),
        "miss": int(((pred < 3) & severe).sum()),
        "added": int(((pred == 0) & (baseline != 0) & severe).sum()),
        "removed": int(((pred != 0) & (baseline == 0) & severe).sum()),
    }


def assess(y, pred, baseline, alpha=ALPHA):
    if (
        not (y >= 3).all()
        or ((pred != baseline) & ((baseline >= 3) | (pred != 0))).any()
    ):
        raise ValueError("Expected severe patients and protected zero changes only")
    row = events(y, pred, baseline)
    endpoints = {}
    for k, target in LIMITS.items():
        bound = upper(row[k], len(y), alpha)
        endpoints[k] = {
            "events": row[k],
            "rate": row[k] / len(y),
            "upper": bound,
            "limit": target,
            "maximum": maximum_errors(len(y), target, alpha),
            "passes": bound <= target,
        }
    return {
        "patients": len(y),
        "alpha": alpha,
        "endpoints": endpoints,
        "zero_observed_additions": row["added"] == 0,
        "passes": all(v["passes"] for v in endpoints.values()),
    }
