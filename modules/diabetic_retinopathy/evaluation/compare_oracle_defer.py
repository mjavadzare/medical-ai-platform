"""Replay the published referral queues and measure label-aware selection bounds."""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as prev
from modules.diabetic_retinopathy.evaluation import oracle_defer as oracle
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = prev.study.OUTPUT.parent / "oracle_defer"
REFERENCE = "constrained"


def controls():
    with (prev.study.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        historical = {}
        for row in csv.DictReader(f):
            site, arm, seed, cap, name = (
                row.pop(k) for k in ("site", "arm", "seed", "capacity", "method")
            )
            key = (site, arm, int(seed), int(cap), name)
            if key in historical:
                raise ValueError("Duplicate prior result")
            historical[key] = {k: float(v) if v else None for k, v in row.items()}
    return historical


def average(rows):
    return {k: float(mean(row[k] for row in rows)) for k in rows[0]}


def summarize(bounds, rows, atto):
    limits = average(bounds)
    results = {}
    for name, entries in rows.items():
        values = average(entries)
        terms = oracle.decompose(
            atto, values["cost"], limits["oracle_cost"], limits["floor"]
        )
        results[name] = {**values, **terms}
    return {"bounds": limits, "methods": results}


def assess(record, history, site, grades, arm, forecasts, routers, fitted, policy):
    y = grades.numpy().max(1)
    profiles = defaultdict(list)
    bounds = defaultdict(list)
    results = defaultdict(lambda: defaultdict(list))
    trials = []
    for seed, (a, b) in zip(mv.SEEDS, forecasts, strict=True):
        key = {"site": site, "arm": arm, "seed": seed}
        pair = oracle.Pair(y, a[1].argmax(1), b[1].argmax(1))
        for grade in ["all", *np.unique(y).tolist()]:
            keep = y == grade if grade != "all" else np.ones(len(y), bool)
            profile = oracle.Pair(y[keep], pair.a[keep], pair.b[keep]).profile()
            profiles[str(grade)].append(profile)
            record["profiles"].append({**key, "grade": grade, **profile})
        for cap, queues in prev.referral_queues(a, seed, routers, fitted, policy):
            block = {**key, "capacity": cap}
            historical, base, change = prev.outcomes(y, pair.a, pair.b, queues, cap)
            for name, row in historical.items():
                c = {"atto": 0, "dino": 100}.get(name, cap)
                if history.pop((site, arm, seed, c, name)) != row:
                    raise ValueError("Changed referral outcomes")
            if arm == prev.PRIMARY and cap == 20:
                trials.append(
                    (queues[REFERENCE], base[:, 0], base[:, 0] + change[:, 0])
                )
            bound = pair.bounds(cap)
            bounds[str(cap)].append(bound)
            record["bounds"].append({**block, **bound})
            for name, row in historical.items():
                if name in ("atto", "dino"):
                    continue
                weights = (
                    np.full(len(y), bound["budget"] / len(y))
                    if name == "uniform"
                    else risk.refer(queues[name], cap)
                )
                counts = pair.queue(weights)
                np.testing.assert_allclose(
                    counts["cost"], row["patient_cost"], atol=1e-12
                )
                values = {
                    **counts,
                    "misses": row["patient_misses"],
                    "overcalls": row["patient_overcalls"],
                    "error": row["patient_error"],
                }
                results[str(cap)][name].append(values)
                record["queues"].append({**block, "method": name, **values})
    groups = {k: average(rows) for k, rows in profiles.items()}
    budgets = {
        cap: summarize(bound, results[cap], groups["all"]["atto_cost"])
        for cap, bound in bounds.items()
    }
    report = {"profiles": groups, "budgets": budgets}
    if trials:
        primary = budgets["20"]["methods"][REFERENCE]
        uncertainty = oracle.bootstrap(y, trials, prev.DRAWS)
        for metric, entry in uncertainty.items():
            np.testing.assert_allclose(entry["estimate"], primary[metric], atol=1e-12)
        report["paired_20"] = uncertainty
    return report


@torch.no_grad()
def evaluate():
    history = controls()
    sites = {}
    records = defaultdict(list)
    report = {
        "replayed": len(history),
        "primary": prev.PRIMARY,
        "reference": REFERENCE,
        "draws": prev.DRAWS,
        "sites": sites,
    }
    for inputs in prev.frozen_forecasts():
        site, _, arm = inputs[:3]
        sites.setdefault(site, {})[arm] = assess(records, history, *inputs)
        if arm == prev.PRIMARY:
            print(site, sites[site][arm]["paired_20"], flush=True)
    if history:
        raise ValueError("Historical replay incomplete")
    save_result("comparison.json", report, directory=OUTPUT)
    for name, rows in records.items():
        with (OUTPUT / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
