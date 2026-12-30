"""Repeated nested patient-budget experiments. See docs/label-efficient-protocol.md."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import label_adaptation as heads
from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.evaluation import representation_probes as prior
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "label_efficient"
BUDGETS = (10, 25, 50, 100, 200)
REPEATS = 10


def prefix(train, fold, repeat, budget):
    if budget > len(train):
        raise ValueError("Insufficient training patients")
    return np.random.default_rng([42, fold, repeat]).permutation(train)[:budget]


def wins(y, score):
    pos = score[y == 0, None]
    neg = score[None, y != 0]
    return (pos > neg) + 0.5 * (pos == neg)


def paired_draws(y, baseline, adapted, seed, draws=prior.DRAWS):
    """Resampling the same patients across repeats commutes with averaging pair wins."""
    diff = np.mean([wins(y, s) for s in adapted], axis=0) - wins(y, baseline)
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(y)))
    for g in np.unique(y):
        mask = y == g
        n = int(mask.sum())
        weights[:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return ((weights[:, y == 0] @ diff) * weights[:, y != 0]).sum(1) / diff.size


def metrics(y, score):
    call = score >= 0
    return np.array(
        [
            roc_auc_score(y == 0, score),
            call[y == 0].sum(),
            call[y > 0].sum(),
            call[y >= 3].sum(),
        ]
    )


def summarize(parts, y):
    # Fold AUROCs have equal weight. Rates pool counts because severe cases are sparse.
    a = np.asarray(parts)
    auc = a[:, :, 0].mean(axis=0)
    denom = np.array([(y == 0).sum(), (y > 0).sum(), (y >= 3).sum()])
    rates = a[:, :, 1:].sum(axis=0) / denom
    return {
        "auc": float(auc.mean()),
        "repeat_sd": float(auc.std(ddof=1)) if len(auc) > 1 else None,
        "zero_recall": float(rates[:, 0].mean()),
        "false_zero": float(rates[:, 1].mean()),
        "severe_to_zero": float(rates[:, 2].mean()),
    }


def run(site, name, fields, cohort, old, rows):
    x, y = cohort.x[name], cohort.y
    folds = list(prior.folds(y == 0))
    sizes = [len(train) for train, _ in folds]
    budgets = [b for b in BUDGETS if b <= min(sizes)]
    source = heads.transfer(fields, x)
    refs = defaultdict(list)
    by_size = {}
    for k, (train, test) in enumerate(folds):
        local = prior.local_scores(x, y, train, test)
        for key, score in (("source", source[test]), ("local", local)):
            m = metrics(y[test], score)
            np.testing.assert_allclose(m[0], old["folds"][k][key], atol=1e-12, rtol=0)
            refs[key].append([m])
    reference = {key: summarize(parts, y) for key, parts in refs.items()}
    result = {
        "reference": reference,
        "train_sizes": sizes,
        "skipped": sorted(set(BUDGETS) - set(budgets)),
        "curves": by_size,
    }
    for budget in budgets:
        parts = defaultdict(list)
        single = 0
        bootstrap = []
        for k, (train, test) in enumerate(folds):
            chunk = defaultdict(list)
            adapted = []
            for r in range(REPEATS):
                support = prefix(train, k, r, budget)
                nzero = int((y[support] == 0).sum())
                single += int(nzero in (0, budget))
                scores = heads.adapt(fields, x, y, support, test)
                for method, score in scores.items():
                    m = metrics(y[test], score)
                    chunk[method].append(m)
                    rows.append([site, name, budget, k, r, nzero, method, *m.tolist()])
                adapted.append(scores["anchored"])
            for method, block in chunk.items():
                parts[method].append(block)
            if name == "dinov3" and budget == 50 and site in data.SITES:
                bootstrap.append(paired_draws(y[test], source[test], adapted, 42 + k))
        methods = {key: summarize(v, y) for key, v in parts.items()}
        for record in methods.values():
            record["vs_source"] = record["auc"] - reference["source"]["auc"]
            record["vs_linear"] = record["auc"] - methods["linear"]["auc"]
        by_size[str(budget)] = {"single_class": single, "methods": methods}
        if bootstrap:
            result["primary"] = {
                "delta": methods["anchored"]["vs_source"],
                "ci95": np.quantile(
                    np.mean(bootstrap, axis=0), [0.025, 0.975]
                ).tolist(),
            }
    return result


def evaluate():
    old = json.loads((data.OUTPUT / "probes.json").read_text(encoding="utf8"))["sites"]
    source, _, targets = data.load()
    fields = {
        name: [heads.Field(f.x[name], f.y == 0) for f in source]
        for name in data.ENCODERS
    }
    sites, rows = {}, []
    for site, cohort in targets.items():
        block = {"counts": np.bincount(cohort.y, minlength=5).tolist(), "encoders": {}}
        for name in data.ENCODERS:
            out = run(site, name, fields[name], cohort, old[site]["probes"][name], rows)
            block["encoders"][name] = out
            print(site, name, out.get("primary", "complete"), flush=True)
        sites[site] = block
    save_result(
        "comparison.json",
        {
            "budgets": BUDGETS,
            "repeats": REPEATS,
            "seed": 42,
            "draws": prior.DRAWS,
            "C": prior.C,
            "sites": sites,
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "folds.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "site",
                "encoder",
                "budget",
                "fold",
                "repeat",
                "support_zeros",
                "method",
                "auc",
                "zero_calls",
                "false_zeros",
                "severe_zeros",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
