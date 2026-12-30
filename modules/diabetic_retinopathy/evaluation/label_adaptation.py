"""Low-budget grade-zero heads on patient features, with fixed source priors."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from modules.diabetic_retinopathy.evaluation import representation_probes as prior


def covariance_action(centered, w, power):
    """Apply a shrunk covariance power via its smaller patient Gram matrix."""
    q = centered / np.sqrt(len(centered) - 1)
    values, u = np.linalg.eigh(q @ q.T)
    # Rationalized divided differences stay finite in the null space.
    root = np.sqrt(0.5 * (1 + values.clip(min=0)))
    base = np.sqrt(0.5)
    factor = 0.5 / (root + base)
    if power == -0.5:
        factor = -factor / (root * base)
        base = 1 / base
    elif power != 0.5:
        raise ValueError("Expected square root or inverse square root")
    return base * w + q.T @ (u @ (factor * (u.T @ (q @ w))))


def residual(x, labels, offset):
    design = np.column_stack((x, np.ones(len(x))))
    y = labels.astype(int)
    weights = len(y) / (2 * np.bincount(y)[y])

    def objective(delta):
        score = offset + design @ delta
        loss = weights @ (np.logaddexp(0, score) - y * score)
        grad = design.T @ (weights * (expit(score) - y))
        return prior.C * loss + delta @ delta / 2, prior.C * grad + delta

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def prototype(x, labels, test):
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    pos, neg = z[labels].mean(0), z[~labels].mean(0)
    return (scaler.transform(test) - (pos + neg) / 2) @ (pos - neg)


class Field:
    def __init__(self, x, labels):
        self.x, self.labels = x, labels
        self.model = prior.fit(x, labels)
        scaler, head = self.model
        self.color = covariance_action(scaler.transform(x), head.coef_[0], 0.5)

    def coral(self, x, test):
        scaler, head = self.model
        z = scaler.transform(x)
        center = z.mean(0)
        direction = covariance_action(z - center, self.color, -0.5)
        return (scaler.transform(test) - center) @ direction + head.intercept_[0]

    def anchored(self, x, labels, test):
        scaler, head = self.model
        z = scaler.transform(x)
        delta = residual(z, labels, head.decision_function(z))
        return (
            self.model.decision_function(test)
            + scaler.transform(test) @ delta[:-1]
            + delta[-1]
        )

    def joint(self, x, labels, test):
        model = prior.fit(np.vstack((self.x, x)), np.r_[self.labels, labels])
        return model.decision_function(test)


def transfer(fields, test):
    return np.mean([f.model.decision_function(test) for f in fields], axis=0)


def adapt(fields, x, y, support, test):
    if (
        np.intersect1d(support, test).size
        or len(np.unique(support)) != len(support)
        or len(support) < 2
    ):
        raise ValueError("Need distinct support patients disjoint from test")
    train, labels, held = x[support], y[support] == 0, x[test]
    scores = {
        "coral": np.mean([f.coral(train, held) for f in fields], axis=0),
        "joint": np.mean([f.joint(train, labels, held) for f in fields], axis=0),
    }
    if labels.all() or not labels.any():
        fallback = transfer(fields, held)
        scores.update(dict.fromkeys(("linear", "prototype", "anchored"), fallback))
    else:
        scores.update(
            linear=prior.fit(train, labels).decision_function(held),
            prototype=prototype(train, labels, held),
            anchored=np.mean([f.anchored(train, labels, held) for f in fields], axis=0),
        )
    return scores
