"""Constrained residual heads and one-sided patient release rules."""

from functools import cache

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

from modules.diabetic_retinopathy.evaluation import label_adaptation as heads


def projection(design, logits):
    """Minimum-norm correction d with design @ d <= -1 - logits."""
    if len(design) == 0 or logits.max() <= -1:
        return np.zeros(design.shape[1])
    violation = logits + 1
    gram = design @ design.T

    def dual(weights):
        value = gram @ weights
        return weights @ (0.5 * value - violation), value - violation

    result = minimize(
        dual,
        np.zeros(len(design)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * len(design),
        options={"ftol": 1e-15, "gtol": 1e-10},
    )
    delta = -design.T @ result.x
    if not result.success or np.max(design @ delta + violation) > 1e-6:
        raise RuntimeError("Severe margin projection failed")
    return delta


def fit_scores(fields, train, grades, query):
    """Query rows may include calibration and test patients, never used to fit."""
    labels = grades == 0
    single = labels.all() or not labels.any()
    anchored, projected, joint = [], [], []
    for field in fields:
        scaler, head = field.model
        z = scaler.transform(train)
        q = scaler.transform(query)
        base = head.decision_function(z)
        delta = np.zeros(z.shape[1] + 1) if single else heads.residual(z, labels, base)
        score = head.decision_function(q) + q @ delta[:-1] + delta[-1]
        anchored.append(score)
        severe = grades >= 3
        design = np.column_stack((z[severe], np.ones(severe.sum())))
        correction = projection(design, base[severe] + design @ delta)
        projected.append(score + q @ correction[:-1] + correction[-1])
        joint.append(field.joint(train, labels, query))
    return {
        "anchored": np.mean(anchored, axis=0),
        "projected": np.mean(projected, axis=0),
        "joint": np.mean(joint, axis=0),
    }


@cache
def confidence_rank(n):
    # Largest k for which the lower binomial tail through k-1 is at most .05.
    return int(np.count_nonzero(binom.cdf(np.arange(n), n, 0.1) <= 0.05))


def cutoff(scores, divisor=10, confidence=False):
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid calibration scores")
    n = len(scores)
    rank = confidence_rank(n) if confidence else (n + 1) // divisor
    return np.sort(scores)[-rank] if rank else np.inf


def rules(source, grades, scores, nfit):
    """Source spans the entire budget then test. Other scores start at calibration."""
    if not 0 < nfit < len(grades) < len(source):
        raise ValueError("Need fit, calibration and test patients")
    y = grades[nfit:]
    n = len(y)
    suffix = {"source": source[nfit:], **scores}
    if any(
        len(v) != len(source) - nfit or not np.isfinite(v).all()
        for v in suffix.values()
    ):
        raise ValueError("Misaligned or invalid scores")
    limits = {key: cutoff(value[:n][y > 0]) for key, value in suffix.items()}
    out = {
        key: (value[n:] > limits[key], np.isfinite(limits[key]))
        for key, value in suffix.items()
    }
    all_limit = cutoff(source[: len(grades)][grades > 0])
    out["source_all"] = (source[len(grades) :] > all_limit, np.isfinite(all_limit))
    p = scores["projected"]
    out["fixed"] = (p[n:] >= 0, True)
    out["agreement"] = (
        out["projected"][0] & out["source"][0],
        out["projected"][1] and out["source"][1],
    )
    severe = max(limits["projected"], cutoff(p[:n][y >= 3], divisor=20))
    out["severity"] = (p[n:] > severe, np.isfinite(severe))
    pac = cutoff(p[:n][y > 0], confidence=True)
    out["confidence"] = (p[n:] > pac, np.isfinite(pac))
    return out
