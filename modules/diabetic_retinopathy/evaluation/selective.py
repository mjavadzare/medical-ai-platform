"""Label-free scores, error learning and tie-aware selective prediction metrics."""

import numpy as np
from scipy.special import expit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LEVELS = (50, 70, 80, 90)
RULES = ("confidence", "entropy", "margin", "disagreement", "learned")


def entropy(p):
    return -xlogy(p, p).sum(-1)


def features(members):
    """Input shape is members by images by grades. Larger scores mean less certain."""
    if (
        members.ndim != 3
        or members.shape[2] != 5
        or min(members.shape) == 0
        or not np.isfinite(members).all()
        or (members < 0).any()
        or not np.allclose(members.sum(2), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("Expected finite five-grade distributions")
    p = members.mean(0)
    top = np.sort(p, axis=1)
    h = entropy(p)
    scores = np.column_stack(
        (
            1 - top[:, -1],
            h,
            1 - (top[:, -1] - top[:, -2]),
            np.maximum(0, h - entropy(members).mean(0)),
        )
    )
    distance = (p * np.abs(np.arange(5) - p.argmax(1)[:, None])).sum(1)
    return p, np.column_stack((scores, p, distance))


def fit_error(x, wrong, orders):
    if (
        orders < 1
        or len(x) != len(wrong)
        or len(x) % orders
        or not np.array_equal(np.unique(wrong), [0, 1])
    ):
        raise ValueError("Need matched orders and both error outcomes")
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1.0, max_iter=1000, tol=1e-9).fit(
        scaler.transform(x), wrong, sample_weight=np.full(len(x), 1 / orders)
    )
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError("Error model did not converge")
    weights = model.coef_[0] / scaler.scale_
    return {
        "weights": weights.tolist(),
        "intercept": float(model.intercept_[0] - scaler.mean_ @ weights),
    }


def uncertainty(x, model):
    learned = expit(x @ np.asarray(model["weights"]) + model["intercept"])
    return {**dict(zip(RULES[:-1], x[:, :4].T, strict=True)), "learned": learned}


def thresholds(scores):
    """Retain strictly below the first score outside each source budget."""
    values = np.sort(np.asarray(scores))
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid calibration scores")
    return {str(c): float(values[len(values) * c // 100]) for c in LEVELS}


def risk_curve(wrong, scores):
    """Expected error at each prefix when equal scores are randomly ordered."""
    if (
        scores.ndim != 1
        or wrong.shape != scores.shape
        or not len(scores)
        or not np.isfinite(scores).all()
        or not np.isin(wrong, [0, 1]).all()
    ):
        raise ValueError("Invalid ranking inputs")
    ix = np.argsort(scores)
    ordered = scores[ix]
    losses = wrong[ix].astype(float)
    if np.any(np.diff(ordered) == 0):
        starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]
        sizes = np.diff(np.r_[starts, len(scores)])
        losses = np.repeat(np.add.reduceat(losses, starts) / sizes, sizes)
    return np.cumsum(losses) / np.arange(1, len(scores) + 1)


def decisions(y, pred, scores, cut):
    """Pooled counts for one or more orders. Return null for undefined rates."""
    keep = scores < cut
    wrong = y != pred
    severe = y >= 3
    missed = severe & (pred < 3)

    def ratio(num, den):
        return float(num / den) if den else None

    return {
        "coverage": float(keep.mean()),
        "risk": ratio((wrong & keep).sum(), keep.sum()),
        "mae": ratio(np.abs(y - pred)[keep].sum(), keep.sum()),
        "error_capture": ratio((wrong & ~keep).sum(), wrong.sum()),
        "severe_coverage": ratio((keep & severe).sum(), severe.sum()),
        "retained_miss_rate": ratio((missed & keep).sum(), (severe & keep).sum()),
        "kept": int(keep.sum()),
        "kept_errors": int((wrong & keep).sum()),
        "kept_misses": int((missed & keep).sum()),
        "referred_by_grade": np.bincount(y[~keep], minlength=5).tolist(),
    }
