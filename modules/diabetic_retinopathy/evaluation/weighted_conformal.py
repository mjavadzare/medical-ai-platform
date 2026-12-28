"""Weighted split conformal with an explicit mass at infinity per query."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def thresholds(scores, calibration, query):
    """90% weighted empirical quantiles. A query heavier than 1/9 of finite mass gets infinity."""
    if (
        any(
            x.ndim != 1 or not len(x) or not np.isfinite(x).all()
            for x in (scores, calibration, query)
        )
        or scores.shape != calibration.shape
        or (calibration < 0).any()
        or not calibration.any()
        or (query < 0).any()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Invalid scores or importance weights")
    order = np.argsort(scores)
    cumulative = np.cumsum(calibration[order], dtype=float)
    rank = np.searchsorted(10 * cumulative, 9 * (cumulative[-1] + query), side="left")
    return np.r_[scores[order], np.inf][rank]


def log_ratios(source, target, calibration, query):
    """Balanced domain priors make target/source odds an estimated density ratio."""
    blocks = (source, target, calibration, query)
    if any(x.ndim != 2 or not len(x) or not np.isfinite(x).all() for x in blocks):
        raise ValueError("Invalid domain features")
    if len({x.shape[1] for x in blocks}) != 1:
        raise ValueError("Inconsistent domain representation")
    train = np.vstack([source, target]).astype(float, copy=False)
    labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    scale = StandardScaler().fit(train)
    classifier = LogisticRegression(
        class_weight="balanced", C=0.1, solver="lbfgs", tol=1e-7, max_iter=1000
    )
    classifier.fit(scale.transform(train), labels)
    if classifier.n_iter_.max() >= classifier.max_iter:
        raise RuntimeError("Domain classifier did not converge")
    cal, test = (
        classifier.decision_function(scale.transform(x.astype(float, copy=False)))
        for x in (calibration, query)
    )
    auc = roc_auc_score(np.r_[np.zeros(len(cal)), np.ones(len(test))], np.r_[cal, test])
    return cal, test, float(auc)


def predict(scores, cal_log, test_log, *, clipped):
    limit = np.log(10) if clipped else 40.0
    cal = np.exp(np.clip(cal_log, -limit, limit))
    test = np.exp(np.clip(test_log, -limit, limit))
    cuts = thresholds(scores, cal, test)
    mass = test / (cal.sum() + test)
    return cuts, {
        "ess": float(cal.sum() ** 2 / (cal @ cal)),
        "largest_weight": float(cal.max() / cal.sum()),
        "query_mass": float(mass.mean()),
        "infinite_fraction": float(np.isinf(cuts).mean()),
    }
