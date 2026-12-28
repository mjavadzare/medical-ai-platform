"""Semi-supervised LAC cutoffs from labeled grades and unlabeled predictions."""

import numpy as np

from modules.diabetic_retinopathy.evaluation import conformal as cp

METHODS = ("semicp", "neighbors5", "pseudo", "soft_corrected", "rank_control")


def donor_scores(pseudo, observed, k):
    """Correct each unlabeled pseudo-score using k nearest labeled residuals."""
    n = len(observed)
    distance = np.abs(pseudo[n:, None] - pseudo[None, :n])
    donors = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return pseudo[n:, None] + (observed - pseudo[:n])[donors]


def soft_cut(p, y, rank):
    """Invert a corrected score CDF at rank / pool size, grouping exact ties."""
    m, n = len(p), len(y)
    # Each labeled image adds a signed correction to its model-implied CDF.
    mass = p / m
    mass[:n] -= p[:n] / n
    mass[np.arange(n), y] += 1 / n
    values, inverse = np.unique((1 - p).ravel(), return_inverse=True)
    jumps = np.bincount(inverse, weights=mass.ravel())
    cdf = np.maximum.accumulate(np.cumsum(jumps))
    # Allow for summation error when the quantile falls on a boundary.
    return float(values[np.searchsorted(cdf, rank / m - 1e-12)])


def cutoffs(p, y):
    """Only the first len(y) rows have labels. No evaluation data are needed."""
    if (
        y.ndim != 1
        or not 5 <= len(y) <= len(p)
        or not np.issubdtype(y.dtype, np.integer)
        or not np.isin(y, np.arange(5)).all()
    ):
        raise ValueError("Expected at least five labeled rows in the pool")
    scores = cp.scores(p)["lac"]
    n, m = len(y), len(p)
    observed = scores[np.arange(n), y]
    rank = (90 * (m + 1) + 99) // 100
    if m == n or rank > m:
        return dict.fromkeys(METHODS, cp.quantile(observed, 90) if m == n else 1.0)

    pseudo = scores.min(axis=1)
    estimates = donor_scores(pseudo, observed, 5)
    # Replication implements weights only. The effective rank stays fixed.
    mixture = np.r_[np.repeat(observed, 5), estimates.ravel()]
    matched = (rank * n + m - 1) // m
    return {
        "semicp": cp.quantile(np.r_[observed, estimates[:, 0]], 90),
        "neighbors5": float(np.sort(mixture)[5 * rank - 1]),
        "pseudo": cp.quantile(np.r_[observed, pseudo[n:]], 90),
        "soft_corrected": soft_cut(p, y, rank),
        "rank_control": float(np.sort(observed)[matched - 1]),
    }
