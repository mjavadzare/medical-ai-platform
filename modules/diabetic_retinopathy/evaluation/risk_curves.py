"""Held-out patient study of risk-controlled adaptation at fixed total budgets."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import label_curves as prior
from modules.diabetic_retinopathy.evaluation import representation_probes as probes
from modules.diabetic_retinopathy.evaluation import risk_adaptation as risk
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = prior.OUTPUT.parent / "risk_adaptation"
REPEATS = prior.REPEATS
DRAWS = 2000
RATES = ("zero_recall", "false_zero", "severe_to_zero")


def split(train, test, k, r, budget, nfit):
    ids = prior.prefix(train, k, r, budget)
    order = np.r_[ids, test]
    if len(np.unique(order)) != len(order) or not 0 < nfit < budget:
        raise ValueError("Require separate patient sets")
    return order[:nfit], order[nfit:budget], test


def paired(y, folds, difference):
    """Resample patients with all their repeat decisions kept together."""
    rng = np.random.default_rng(42)
    out = {}
    for key, mask in zip(RATES, (y == 0, y > 0, y >= 3), strict=True):
        draws = np.zeros(DRAWS)
        for _, test in folds:
            for g in np.unique(y[test][mask[test]]):
                idx = test[y[test] == g]
                draws += rng.choice(difference[idx], (DRAWS, len(idx))).sum(1)
        out[key] = {
            "delta": float(difference[mask].mean()),
            "ci95": np.quantile(draws / mask.sum(), [0.025, 0.975]).tolist()
            if mask.sum() > 1
            else None,
        }
    return out


def summarize(y, calls, finite):
    rates = np.stack([calls[:, mask].mean(1) for mask in (y == 0, y > 0, y >= 3)])
    return {
        **dict(zip(RATES, rates.mean(1).tolist(), strict=True)),
        "repeat_sd": dict(zip(RATES, rates.std(1, ddof=1).tolist(), strict=True)),
        "above_10": int((rates[1] > 0.1).sum()),
        "call_fraction": float(calls.mean()),
        "finite_fits": int(finite),
    }


def historical():
    with (prior.OUTPUT / "folds.csv").open(encoding="utf8") as stream:
        return {
            (
                row["site"],
                row["encoder"],
                int(row["budget"]),
                int(row["fold"]),
                int(row["repeat"]),
                row["method"],
            ): np.array(
                [
                    float(row[k])
                    for k in ("auc", "zero_calls", "false_zeros", "severe_zeros")
                ]
            )
            for row in csv.DictReader(stream)
            if row["method"] in ("joint", "anchored")
        }


def experiment(site, name, fields, cohort, source, folds, budget, nfit, old, rows):
    x, y = cohort.x[name], cohort.y
    calls = defaultdict(lambda: np.zeros((REPEATS, len(y)), dtype=bool))
    finite = defaultdict(int)
    ranks = defaultdict(list)
    checked = 0
    fits_without_severe = 0
    for k, (train, test) in enumerate(folds):
        held = y[test]
        for r in range(REPEATS):
            fit, cal, _ = split(train, test, k, r, budget, nfit)
            order = np.r_[fit, cal, test]
            scores = risk.fit_scores(fields, x[fit], y[fit], x[order[nfit:]])
            decisions = risk.rules(source[order], y[order[:budget]], scores, nfit)
            no_severe = int(not (y[fit] >= 3).any())
            fits_without_severe += no_severe
            for method, score in {**scores, "source": source[order[nfit:]]}.items():
                s = score[len(cal) :]
                if nfit in prior.BUDGETS and method in ("anchored", "joint"):
                    key = (site, name, nfit, k, r, method)
                    np.testing.assert_allclose(
                        prior.metrics(held, s), old[key], rtol=0, atol=1e-12
                    )
                    checked += 1
                fpr, tpr, _ = roc_curve(held == 0, s, drop_intermediate=False)
                ranks[method].append(
                    [roc_auc_score(held == 0, s), np.interp(0.1, fpr, tpr)]
                )
            for method, (call, enabled) in decisions.items():
                calls[method][r, test] = call
                finite[method] += int(enabled)
    methods = {}
    for method, values in calls.items():
        methods[method] = summarize(y, values, finite[method])
        for r, v in enumerate(values):
            rows.append(
                [
                    site,
                    name,
                    budget,
                    nfit,
                    r,
                    method,
                    int(v[y == 0].sum()),
                    int(v[y > 0].sum()),
                    int(v[y >= 3].sum()),
                ]
            )
    result = {
        "fit": nfit,
        "calibration": budget - nfit,
        "replayed": checked,
        "without_severe": fits_without_severe,
        "methods": methods,
        "ranking": {
            key: {
                "auc": float(np.mean(a, axis=0)[0]),
                "oracle_recall_at_10": float(np.mean(a, axis=0)[1]),
            }
            for key, a in ranks.items()
        },
    }
    if name == "dinov3" and site in prior.data.SITES and (budget, nfit) == (200, 100):
        diff = calls["projected"].mean(0) - calls["source_all"].mean(0)
        result["paired"] = paired(y, folds, diff)
    return result


def evaluate():
    previous = json.loads(
        (prior.OUTPUT / "comparison.json").read_text(encoding="utf8")
    )["sites"]
    old = historical()
    source, _, targets = prior.data.load()
    fields = {
        name: [risk.heads.Field(f.x[name], f.y == 0) for f in source]
        for name in prior.data.ENCODERS
    }
    sites, rows = {}, []
    for site, cohort in targets.items():
        folds = list(probes.folds(cohort.y == 0))
        counts = np.bincount(cohort.y, minlength=5).tolist()
        if counts != previous[site]["counts"]:
            raise ValueError("Changed cohort")
        encoders = {}
        for name, heads in fields.items():
            baseline = risk.heads.transfer(heads, cohort.x[name])
            runs = {}
            for b in prior.BUDGETS:
                if b > min(len(train) for train, _ in folds):
                    continue
                for nfit in [50, 100, 150] if b == 200 else [b // 2]:
                    runs[f"{b}_{nfit}"] = experiment(
                        site, name, heads, cohort, baseline, folds, b, nfit, old, rows
                    )
            encoders[name] = runs
            print(
                site,
                name,
                sum(v["replayed"] for v in runs.values()),
                runs.get("200_100", {}).get("paired", ""),
                flush=True,
            )
        sites[site] = {"counts": counts, "encoders": encoders}
    save_result(
        "comparison.json",
        {
            "sites": sites,
            "repeats": REPEATS,
            "draws": DRAWS,
            "false_zero_target": 0.1,
            "severe_target": 0.05,
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "repeats.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "site",
                "encoder",
                "budget",
                "fit",
                "repeat",
                "method",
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
