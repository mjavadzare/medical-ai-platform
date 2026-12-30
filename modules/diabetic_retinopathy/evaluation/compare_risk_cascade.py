"""End-to-end evaluation of protected and refill cascades on frozen patient data."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import cascade_gates as gates
from modules.diabetic_retinopathy.evaluation import compare_dro_defer as frozen
from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import grade_zero_source as old
from modules.diabetic_retinopathy.evaluation import label_adaptation as heads
from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.evaluation import risk_cascade as cascade
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = old.OUTPUT.parent / "risk_cascade"
METRICS = (*cascade.ENDPOINTS, "patient_error", "macro_recall", "zero_to_severe")
CELLS = [f"n{i}{j}" for i in range(5) for j in range(5)]


def historical():
    with (old.OUTPUT / "runs.csv").open(encoding="utf8") as stream:
        return {
            (r["site"], int(r["seed"]), r["method"]): [float(r[k]) for k in CELLS]
            for r in csv.DictReader(stream)
            if r["capacity"] == "20"
            and (r["arm"], r["method"])
            in (("original", "patient"), ("joint", "constrained"), ("joint", "dro"))
        }


def measure(y, pred, route, base, original):
    profile = gz.profile(y, pred, pred, route.sent)
    return {
        **{k: profile[k] for k in METRICS},
        "exits": int(route.exits.sum()),
        "referrals": int(route.sent.sum()),
        "replaced": int((route.sent & ~original).sum()),
        "zero_rescues": int(((y == 0) & (base != 0) & (pred == 0)).sum()),
        "new_errors": int(((base == y) & (pred != y)).sum()),
        "corrected": int(((base != y) & (pred == y)).sum()),
        **dict(
            zip(
                CELLS,
                np.asarray(profile["confusion"], int).ravel().tolist(),
                strict=True,
            )
        ),
    }


def summarize(rows):
    means = gz.average(rows)
    matrix = [means.pop(k) for k in CELLS]
    return {**means, "confusion": np.reshape(matrix, (5, 5)).tolist()}


def queue(seed, a, routers, fitted, policy):
    return next(
        q
        for cap, q in frozen.referral_queues(a, seed, routers, fitted, policy)
        if cap == cascade.CAPACITY
    )


def site_results(site, cohort, systems, fields, history, gate_history, prior, records):
    y = cohort.y
    zero = np.zeros(len(y), bool)
    counts = np.bincount(y, minlength=5).tolist()
    if counts != prior["counts"]:
        raise ValueError("Changed grade counts")
    ref = defaultdict(list)
    students, priorities, trials = [], [], []
    for i, seed in enumerate(mv.SEEDS):
        controls = {}
        for arm, (forecasts, routers, fitted, policy) in systems.items():
            a, b = forecasts[i]
            qs = queue(seed, a, routers, fitted, policy)
            for name in ("patient",) if arm == "original" else ("dro", "constrained"):
                sent = risk.refer(qs[name], cascade.CAPACITY)
                route = cascade.Route(zero, sent)
                prediction = route.complete(a[1].argmax(1), b[1][sent].argmax(1))
                controls[name] = (prediction, route)
                if name == "constrained":
                    student = a[1].argmax(1)
                    priority = qs[name]
                    specialist = b[1].argmax(1)
                    guarded = route.complete(
                        gz.decision(a[1], prior["factor"]),
                        gz.decision(b[1][sent], prior["factor"]),
                    )
                    controls["guarded"] = (guarded, route)
        base, original = controls["constrained"]
        for name, (pred, route) in controls.items():
            row = measure(y, pred, route, base, original.sent)
            if name != "guarded" and [row[k] for k in CELLS] != history.pop(
                (site, seed, name)
            ):
                raise ValueError("Changed historical confusion")
            ref[name].append(row)
            records.append(
                {
                    "site": site,
                    "budget": 0,
                    "seed": seed,
                    "repeat": -1,
                    "method": name,
                    **row,
                }
            )
        students.append(student)
        priorities.append(priority)
        trials.append((seed, student, specialist, priority, base, original.sent))
    reference = {k: summarize(v) for k, v in ref.items()}
    expected = prior["arms"]["joint"]["sweep"]["guarded"][str(prior["factor"])]
    np.testing.assert_allclose(reference["guarded"]["confusion"], expected["confusion"])
    results = {"counts": counts, "reference": reference, "budgets": {}}
    for budget in [50] if site == "tianjin_strict" else [50, 200]:
        masks, fold = gates.replay(site, cohort, fields, budget, gate_history)
        rows = defaultdict(list)
        for seed, student, specialist, priority, base, sent in trials:
            for r in range(gates.REPEATS):
                for name in (*masks, "early", "veto"):
                    mode = name if name in ("early", "veto") else "protected"
                    candidate = masks[name if mode == "protected" else "agreement"][r]
                    route = cascade.route(
                        candidate, student, priority, mode=mode, fold=fold
                    )
                    pred = route.complete(student, specialist[route.sent])
                    if mode == "protected":
                        np.testing.assert_array_equal(pred >= 3, base >= 3)
                    row = measure(y, pred, route, base, sent)
                    rows[name].append(row)
                    records.append(
                        {
                            "site": site,
                            "budget": budget,
                            "seed": seed,
                            "repeat": r,
                            "method": name,
                            **row,
                        }
                    )
        methods = {k: summarize(v) for k, v in rows.items()}
        results["budgets"][str(budget)] = methods
        if budget == 200 and site in data.SITES:
            pairs = cascade.paired(
                y, np.stack(students), np.stack(priorities), masks["agreement"]
            )
            for k, p in pairs.items():
                np.testing.assert_allclose(
                    p["delta"],
                    methods["agreement"][k] - reference["constrained"][k],
                    atol=1e-12,
                )
            results.update(paired=pairs, checks=cascade.checks(pairs))
    return results


@torch.no_grad()
def evaluate():
    source, _ = data.load_source()
    fields = {k: [heads.Field(v.x[k], v.y == 0) for v in source] for k in data.ENCODERS}
    old_report = json.loads((old.OUTPUT / "comparison.json").read_text(encoding="utf8"))
    history, gate_history = historical(), gates.controls()
    records, sites = [], {}
    systems = {}
    for raw, (site, grades, arm, *record) in frozen.frozen_batches(
        ("original", "joint")
    ):
        systems[arm] = record
        if arm != "joint":
            continue
        y = grades.numpy().max(1)
        cohort = data.Cohort(
            y, {k: data.bilateral(v, len(y), 1)[:, 0] for k, v in raw.items()}
        )
        prior = {**old_report["sites"][site], "factor": old_report["factor"]}
        sites[site] = site_results(
            site, cohort, systems, fields, history, gate_history, prior, records
        )
        systems.clear()
        print(site, sites[site].get("checks", "complete"), flush=True)
    if history or set(sites) != set(old_report["sites"]):
        raise ValueError("Incomplete historical replay")
    if any(
        (encoder == "convnextv2" and name in gates.GATES)
        or (encoder == "dinov3" and name == "agreement")
        for _, encoder, _, _, name in gate_history
    ):
        raise ValueError("Incomplete gate replay")
    save_result(
        "comparison.json",
        {
            "sites": sites,
            "draws": 2000,
            "repeats": gates.REPEATS,
            "capacity": cascade.CAPACITY,
            "factor": old_report["factor"],
            "passes": all(sites[s]["checks"]["passes"] for s in data.SITES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
