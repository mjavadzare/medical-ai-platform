"""Detection metrics with independent threshold fitting and explicit positives."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve

from modules.diabetic_retinopathy.evaluation.selective import entropy


def prediction(logits):
    """Logits have shape (heads, rows, grades)."""
    if logits.ndim != 3 or logits.shape[-1] != 5 or not np.isfinite(logits).all():
        raise ValueError("Expected finite five-grade logits")
    members = softmax(logits, axis=-1)
    p = members.mean(0)
    scores = {
        "confidence": 1 - p.max(1),
        "entropy": entropy(p),
        "energy": -logsumexp(logits, axis=-1).mean(0),
    }
    if len(members) > 1:
        scores["disagreement"] = np.maximum(0, entropy(p) - entropy(members).mean(0))
    return p, scores


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))


class Distances:
    def __init__(self, train, y):
        if len(train) < 10 or len(train) != len(y) or set(y) != set(range(5)):
            raise ValueError("Need ten or more references and five grades")
        self.bank = unit(train)
        self.means = np.stack([train[y == i].mean(0) for i in range(5)])
        self.precision = (
            LedoitWolf(assume_centered=True).fit(train - self.means[y]).precision_
        )

    def __call__(self, x):
        d = cdist(unit(x), self.bank)
        maha = cdist(x, self.means, metric="mahalanobis", VI=self.precision)
        return {"knn": np.partition(d, 9, axis=1)[:, 9], "mahalanobis": maha.min(1)}


def detect(cal, negative, positive):
    if any(
        a.ndim != 1 or not len(a) or not np.isfinite(a).all()
        for a in (cal, negative, positive)
    ):
        raise ValueError("Invalid detector scores")
    cut = np.quantile(cal, 0.95, method="higher")
    y = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    s = np.r_[negative, positive]
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "fpr95": float(fpr[tpr >= 0.95][0]),
        "negative_flag": float(np.mean(negative > cut)),
        "positive_flag": float(np.mean(positive > cut)),
    }


def benchmark(scores):
    results = {}
    for name, block in scores.items():
        if name in ("cal", "aptos"):
            continue
        negative = "ddr" if name == "ungradable" else "aptos"
        results[name] = {
            k: detect(scores["cal"][k], scores[negative][k], v)
            for k, v in block.items()
        }
        if name == "ungradable":
            results["ungradable_vs_aptos"] = {
                k: detect(scores["cal"][k], scores["aptos"][k], v)
                for k, v in block.items()
            }
    return results
