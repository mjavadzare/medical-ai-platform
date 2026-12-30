"""Label-controlled domain probes, distribution distances and within-cohort geometry."""

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.evaluation import representation_probes as probes
from modules.diabetic_retinopathy.training.train_grl import save_result


def centered_gram(x):
    """U-center a linear Gram matrix for unbiased HSIC, with zero diagonal."""
    n = len(x)
    if n < 4:
        raise ValueError("At least four observations required")
    k = x @ x.T
    np.fill_diagonal(k, 0)
    offset = k.sum(axis=1) / (n - 2)
    result = k - offset[:, None] - offset[None, :] + offset.sum() / (n - 1)
    np.fill_diagonal(result, 0)
    return result


def alignment(a, b):
    if a.shape != b.shape:
        raise ValueError("Require aligned patient rows")
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        raise ValueError("Degenerate representation")
    return float(np.sum(a * b) / norm)


def spectrum(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    if not s.sum():
        raise ValueError("Constant features")
    p = s[s > 0] / s.sum()
    return {"rank": float(np.exp(-p @ np.log(p))), "pc1": float(s[0] ** 2 / (s @ s))}


def distance(a, b, bandwidth):
    if a.shape != b.shape or len(a) < 2 or bandwidth <= 0:
        raise ValueError("Invalid samples or bandwidth")

    def kernel(d):
        return np.exp(-d / (2 * bandwidth)).mean()

    mmd = (
        kernel(pdist(a, "sqeuclidean"))
        + kernel(pdist(b, "sqeuclidean"))
        - 2 * kernel(cdist(a, b, "sqeuclidean"))
    )
    covariance = np.cov(a, rowvar=False) - np.cov(b, rowvar=False)
    return {
        "mmd2": float(mmd),
        "coral": float(np.sum(covariance**2) / (4 * a.shape[1] ** 2)),
    }


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def geometry(cohort):
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(10):
        chosen = rng.choice(len(cohort.y), 100, replace=False)
        x, z = [cohort.x[name][chosen] for name in data.ENCODERS]
        a, b = centered_gram(x), centered_gram(z)
        order = rng.permutation(len(chosen))
        row = {"cka": alignment(a, b), "shuffle": alignment(a, b[np.ix_(order, order)])}
        for name, features in zip(data.ENCODERS, (x, z), strict=True):
            row.update({name + "_" + k: v for k, v in spectrum(features).items()})
        rows.append(row)
    return average(rows)


def site_auc(x, rng):
    labels = np.arange(100) < 50
    held = []
    for train, test in probes.folds(labels, int(rng.integers(2**31))):

        def predict(y, train=train, test=test):
            scores = probes.fit(x[train], y).decision_function(x[test])
            return roc_auc_score(labels[test], scores)

        held.append((predict(labels[train]), predict(rng.permutation(labels[train]))))
    return dict(zip(("auc", "shuffle"), np.mean(held, axis=0).tolist(), strict=True))


def compare(field, target, name):
    x = field.x[name]
    a = x[field.y == 0]
    b = target.x[name][target.y == 0]
    if min(len(a), len(b)) < 50:
        raise ValueError("Need 50 zero patients per source")
    rng = np.random.default_rng(42)
    domains = []
    for _ in range(10):
        rows = np.vstack(
            [bank[rng.choice(len(bank), 50, replace=False)] for bank in (a, b)]
        )
        domains.append(site_auc(rows, rng))
    scaler = StandardScaler().fit(x)
    a, b = scaler.transform(a), scaler.transform(b)
    width = float(np.median(pdist(a, "sqeuclidean")))
    within, cross = [], []
    for _ in range(20):
        first, second = np.split(rng.choice(len(a), 50, replace=False), 2)
        sample = rng.choice(len(b), 25, replace=False)
        within.append(distance(a[first], a[second], width))
        cross.append(distance(a[first], b[sample], width))
    return {
        "domain": average(domains),
        "bandwidth_squared": width,
        "within": average(within),
        "cross": average(cross),
    }


def evaluate():
    source, held, targets = data.load()
    structure = {
        "training": average([geometry(t) for t in source]),
        "validation": average([geometry(t) for t in held]),
    }
    sites = {}
    for site, cohort in targets.items():
        structure[site] = geometry(cohort)
        sites[site] = {
            name: [compare(f, cohort, name) for f in source] for name in data.ENCODERS
        }
        print(site, flush=True)
    save_result(
        "geometry.json", {"geometry": structure, "sites": sites}, directory=data.OUTPUT
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
