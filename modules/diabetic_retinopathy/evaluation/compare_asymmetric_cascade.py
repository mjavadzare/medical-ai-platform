"""Replay and compare protected five-grade cascades at fixed referral capacity."""

import csv
from collections import Counter, defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import asymmetric_cascade as policy
from modules.diabetic_retinopathy.evaluation import compare_risk_cascade as prior
from modules.diabetic_retinopathy.evaluation import (
    risk_curves,
    robust_metrics,
    shift_metrics,
)
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = prior.OUTPUT.parent / "asymmetric_cascade"
ENCODER = "convnextv2"
SEEDS = prior.mv.SEEDS
REPEATS = risk_curves.REPEATS
CONTROLS = ("agreement", "confidence", "projected")
LOSSES = {"asymmetric": policy.COST, "half": policy.loss(0.5), "double": policy.loss(2)}


def historical():
    with (prior.OUTPUT / "runs.csv").open(encoding="utf8") as stream:
        return {
            (
                row["site"],
                int(row["budget"]),
                int(row["seed"]),
                int(row["repeat"]),
                row["method"],
            ): [int(row[k]) for k in prior.CELLS]
            for row in csv.DictReader(stream)
            if row["method"] in (*CONTROLS, "constrained")
        }


def paired(y, student, priority, frequency, draws=2000):
    """The two policies coincide for every referral, including after reranking."""
    base = []
    for a, f in zip(student, frequency, strict=True):
        active = f * np.isin(a, [1, 2])
        base.append(
            np.column_stack(
                (
                    active * (policy.COST[y, 0] - policy.COST[y, a]),
                    prior.cascade.differences(y, a, f),
                )
            )
        )
    terms = np.stack(base)
    high = (y >= 3).sum()
    norm = np.array([len(y), len(y), (y == 0).sum(), (y > 0).sum(), high, high])
    inputs = (priority, terms, -terms, norm)
    point = shift_metrics.estimate(inputs, np.arange(len(y))[None])[0].mean(0)
    boots = np.concatenate(
        [
            shift_metrics.estimate(inputs, ix).mean(1)
            for ix in robust_metrics.resamples(y, draws, observed_only=True)
        ]
    )
    return {
        key: {
            "delta": float(point[i]),
            "ci95": np.quantile(boots[:, i], [0.025, 0.975]).tolist(),
        }
        for i, key in enumerate(("asymmetric", *prior.cascade.ENDPOINTS))
    }


def learn_site(y, x, fields, probabilities, budget, log):
    source = prior.heads.transfer(fields, x)
    masks = defaultdict(lambda: np.zeros((len(SEEDS), REPEATS, len(y)), bool))
    for fold, (train, test) in enumerate(risk_curves.probes.folds(y == 0)):
        for r in range(REPEATS):
            fit, cal, _ = risk_curves.split(train, test, fold, r, budget, budget // 2)
            query = np.r_[cal, test]
            score = policy.ranks.fit_scores(fields, x[fit], y[fit], x[query])[
                "projected"
            ]
            ranks = policy.rank_masks(y[cal], source[query], score)
            cutoff = policy.ranks.cutoff(score[: len(cal)][y[cal] > 0], confidence=True)
            for i, p in enumerate(probabilities):
                choices, audit = policy.learn(y[cal], p[fit], p[query], ranks)
                choices["confidence"] = score[len(cal) :] > cutoff
                for key, mask in choices.items():
                    masks[key][i, r, test] = mask
                for key, (name, feasible, front) in audit.items():
                    log[key].append((name, feasible, front, int((y[cal] >= 3).sum())))
    return masks


def selection_summary(entries):
    return {
        "policies": dict(Counter(v[0] for v in entries)),
        "no_severe": sum(v[3] == 0 for v in entries),
        "mean_feasible": float(np.mean([v[1] for v in entries])),
        "mean_frontier": float(np.mean([v[2] for v in entries])),
    }


def evaluate_site(site, y, x, fields, record, history, rows):
    forecasts, routers, fitted, frozen = record
    p = np.stack([a[1] for a, b in forecasts])
    students = p.argmax(2)
    queues = np.stack(
        [
            prior.queue(seed, a, routers, fitted, frozen)["constrained"]
            for seed, (a, b) in zip(SEEDS, forecasts, strict=True)
        ]
    )
    referrals = [prior.risk.refer(q, 20) for q in queues]
    specialists = [
        b[1][sent].argmax(1) for (_, b), sent in zip(forecasts, referrals, strict=True)
    ]
    bases = [
        np.where(sent, 0, student)
        for sent, student in zip(referrals, students, strict=True)
    ]
    for i, sent in enumerate(referrals):
        bases[i][sent] = specialists[i]

    def evaluate_mask(i, b, r, key, mask):
        route = prior.cascade.route(mask, students[i], queues[i])
        pred = route.complete(students[i], specialists[i])
        np.testing.assert_array_equal(route.sent, referrals[i])
        np.testing.assert_array_equal(pred >= 3, bases[i] >= 3)
        row = prior.measure(y, pred, route, bases[i], referrals[i])
        row.update(
            {name: float(matrix[y, pred].mean()) for name, matrix in LOSSES.items()}
        )
        if key in (*CONTROLS, "constrained"):
            expected = history.pop((site, b, SEEDS[i], r, key))
            if [row[k] for k in prior.CELLS] != expected:
                raise ValueError("Prior patient confusion changed")
        rows.append(
            {
                "site": site,
                "budget": b,
                "seed": SEEDS[i],
                "repeat": r,
                "method": key,
                **row,
            }
        )
        return row

    reference = prior.summarize(
        [
            evaluate_mask(i, 0, -1, "constrained", np.zeros(len(y), bool))
            for i in range(len(SEEDS))
        ]
    )
    result = {
        "counts": np.bincount(y, minlength=5).tolist(),
        "reference": reference,
        "budgets": {},
    }
    for budget in [50] if site == "tianjin_strict" else [50, 200]:
        log = defaultdict(list)
        masks = learn_site(y, x, fields, p, budget, log)
        methods = {
            key: prior.summarize(
                [
                    evaluate_mask(i, budget, r, key, v[i, r])
                    for i in range(len(SEEDS))
                    for r in range(REPEATS)
                ]
            )
            for key, v in masks.items()
        }
        result["budgets"][str(budget)] = {
            "methods": methods,
            "selection": {k: selection_summary(v) for k, v in log.items()},
        }
        if budget == 200 and site in prior.data.SITES:
            estimates = paired(y, students, queues, masks["selected"].mean(1))
            for k, v in estimates.items():
                np.testing.assert_allclose(
                    v["delta"], methods["selected"][k] - reference[k], atol=1e-12
                )
            checks = prior.cascade.checks(
                {**estimates, "patient_cost": estimates["asymmetric"]}
            )
            result.update(paired=estimates, checks=checks)
    return result


@torch.no_grad()
def evaluate():
    source, _ = prior.data.load_source()
    fields = [prior.heads.Field(v.x[ENCODER], v.y == 0) for v in source]
    rows, sites, history = [], {}, historical()
    checked = len(history)
    for raw, (site, grades, _, *record) in prior.frozen.frozen_batches(("joint",)):
        y = grades.numpy().max(1)
        x = prior.data.bilateral(raw[ENCODER], len(y), 1)[:, 0]
        sites[site] = evaluate_site(site, y, x, fields, record, history, rows)
        print(site, sites[site].get("checks", "complete"), flush=True)
    if history or len(sites) != 6:
        raise ValueError("Incomplete control replay")
    save_result(
        "comparison.json",
        {
            "sites": sites,
            "losses": {k: v.tolist() for k, v in LOSSES.items()},
            "draws": 2000,
            "replayed": checked,
            "capacity": 20,
            "passes": all(sites[k]["checks"]["passes"] for k in prior.data.SITES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
