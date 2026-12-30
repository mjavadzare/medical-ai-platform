"""Source transfer versus held-out local linear recoverability of grade zero."""

import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result

C = 0.01
SPLITS = (10, 20, 30, 40, 50)
DRAWS = 2000


def fit(x, labels):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=1000),
        ).fit(x, labels)


def folds(labels, seed=42):
    if (
        len(np.unique(labels)) != 2
        or np.unique(labels, return_counts=True)[1].min() < 5
    ):
        raise ValueError("Need at least five patients in each class")
    return StratifiedKFold(5, shuffle=True, random_state=seed).split(labels, labels)


def matched(y, train, rng):
    return np.concatenate(
        [
            rng.choice(train[y[train] == 0], 50, replace=False),
            rng.choice(train[y[train] != 0], 100, replace=False),
        ]
    )


def auc_draws(y, score, index):
    """Tie-aware AUC for grade-stratified draws in original patient order."""
    z = y == 0
    if not z.any() or z.all() or not np.all(z[index] == z):
        raise ValueError("Need index draws preserving class positions")
    # Count strict wins and give half credit to tied score pairs.
    p = np.sort(score[index[:, z]], axis=1)
    n = np.sort(score[index[:, ~z]], axis=1)
    values = np.stack(
        [
            np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")
            for a, b in zip(p, n, strict=True)
        ]
    )
    return values.mean(axis=1) / (2 * n.shape[1])


def interval(y, parts, draws=DRAWS):
    differences = []
    for test, local, source in parts:
        grades = y[test]
        # Draw per grade and restore draws to their original grade positions.
        samples = []
        rng = np.random.default_rng(42 + len(differences))
        for start in range(0, draws, 64):
            ix = np.empty((min(64, draws - start), len(test)), dtype=int)
            for grade in np.unique(grades):
                ids = np.flatnonzero(grades == grade)
                ix[:, ids] = rng.choice(ids, size=(len(ix), len(ids)))
            samples.append(auc_draws(grades, local, ix) - auc_draws(grades, source, ix))
        differences.append(np.concatenate(samples))
    return np.quantile(np.mean(differences, axis=0), [0.025, 0.975]).tolist()


def local_scores(x, y, train, test):
    if np.intersect1d(train, test).size:
        raise ValueError("Patient leakage")
    return fit(x[train], y[train] == 0).decision_function(x[test])


def source_scores(source, name, x, ids):
    return np.mean(
        [
            fit(field.x[name][ids], field.y[ids] == 0).decision_function(x)
            for field in source
        ],
        axis=0,
    )


def probe(source, target, name, matched_budget):
    x, y = target.x[name], target.y
    labels = y == 0
    train_ids = np.arange(len(source[0].y))
    transfer = source_scores(source, name, x, train_ids)
    parts = []
    rows = []
    rng = np.random.default_rng(42)
    for train, test in folds(labels):

        def auc(scores, truth=labels[test]):
            return float(roc_auc_score(truth, scores))

        scores = local_scores(x, y, train, test)
        null = fit(x[train], rng.permutation(labels[train])).decision_function(x[test])
        row = {
            "source": auc(transfer[test]),
            "local": auc(scores),
            "shuffled": auc(null),
        }
        parts.append((test, scores, transfer[test]))
        if matched_budget:
            a, b = [], []
            for _ in range(5):
                sub = matched(source[0].y, train_ids, rng)
                a.append(auc(source_scores(source, name, x[test], sub)))
                b.append(auc(local_scores(x, y, matched(y, train, rng), test)))
            row.update(
                matched_source=float(np.mean(a)), matched_local=float(np.mean(b))
            )
        rows.append(row)
    means = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
    sensitivity = {}
    for seed in SPLITS:
        pairs = [
            (
                roc_auc_score(labels[j], transfer[j]),
                roc_auc_score(labels[j], local_scores(x, y, i, j)),
            )
            for i, j in folds(labels, seed)
        ]
        sensitivity[str(seed)] = dict(
            zip(("source", "local"), np.mean(pairs, axis=0).tolist(), strict=True)
        )
    return {
        "folds": rows,
        "means": means,
        "gap": means["local"] - means["source"],
        "ci95": interval(y, parts),
        "splits": sensitivity,
    }


def evaluate():
    source, held, targets = data.load()
    validation = {
        name: [
            float(
                roc_auc_score(
                    v.y == 0, fit(t.x[name], t.y == 0).decision_function(v.x[name])
                )
            )
            for t, v in zip(source, held, strict=True)
        ]
        for name in data.ENCODERS
    }
    sites = {}
    for site, entry in targets.items():
        sites[site] = {
            "counts": np.bincount(entry.y, minlength=5).tolist(),
            "probes": {
                name: probe(source, entry, name, site in data.SITES)
                for name in data.ENCODERS
            },
        }
        print(site, "complete", flush=True)
    save_result(
        "probes.json",
        {"C": C, "draws": DRAWS, "validation": validation, "sites": sites},
        directory=data.OUTPUT,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
