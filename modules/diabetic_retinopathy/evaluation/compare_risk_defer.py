"""Replay frozen graders and compare fixed-capacity referral policies."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_kd as prior
from modules.diabetic_retinopathy.evaluation import compare_encoders as enc
from modules.diabetic_retinopathy.evaluation import compare_patient_external as external
from modules.diabetic_retinopathy.evaluation import compare_risk_kd as risk
from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.evaluation import (
    patient_data,
    patient_frozen,
    robust_metrics,
    tianjin,
)
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import encoder_specific as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof, risk_defer, risk_kd
from modules.diabetic_retinopathy.training.risk_defer_oof import OUTPUT, STUDENTS
from modules.diabetic_retinopathy.training.train_grl import save_result

HISTORY = ("original", "specific", "consensus", *STUDENTS)


def grade(y, pred):
    wrong = pred != y
    misses = int(((y >= 3) & (pred < 3)).sum())
    return {
        "patient_error": float(wrong.mean()),
        "zero_recall": float((pred[y == 0] == 0).mean()),
        "patient_mae": float(np.abs(pred - y).mean()),
        "patient_misses": misses,
        "patient_overcalls": int(((y < 3) & (pred >= 3)).sum()),
        "patient_cost": float((wrong.sum() + 4 * misses) / len(y)),
    }


def measure(y, a, b, sent):
    pred = np.where(sent, b, a)
    return {
        **grade(y, pred),
        "dino_patients": int(sent.sum()),
        "coverage": float((~sent).mean()),
        "retained_error": float((a[~sent] != y[~sent]).mean())
        if not sent.all()
        else None,
    }


def uniform(y, a, b, capacity):
    n = risk_defer.budget(len(y), capacity)
    f = n / len(y)
    x, z = grade(y, a), grade(y, b)
    return {
        **{k: (1 - f) * x[k] + f * z[k] for k in x},
        "dino_patients": n,
        "coverage": 1 - f,
        "retained_error": x["patient_error"],
    }


def summarize(rows):
    return {
        k: None if rows[0][k] is None else float(np.mean([row[k] for row in rows]))
        for k in rows[0]
    }


def assess(
    site, arm, inputs, grades, models, records, expected, routers, original, trained
):
    y = grades.max(1)
    learned = arm in STUDENTS
    blocks = defaultdict(lambda: defaultdict(list))
    trials = defaultdict(list)
    for seed in mv.SEEDS:
        a, b = prior.predict(inputs, models, original, arm, seed)
        student, teacher = a[1].argmax(1), b[1].argmax(1)
        scores = dr.scores(*a, routers[str(seed)]["models"])
        if learned:
            parts = risk_defer.components(*a, trained[arm]["models"][str(seed)])
            losses = [hm.losses(grades, *hm.decisions(*pair)) for pair in (a, b)]
        for cap in risk_defer.CAPACITIES if learned else (20,):
            queues = {k: scores[k] for k in ("patient", "direct")}
            if learned:
                weights = trained[arm]["budgets"][str(cap)]["weights"]
                queues.update(
                    confidence=scores["confidence"],
                    unconstrained=parts[:, 0],
                    constrained=risk_defer.score(parts, weights),
                )
            masks = {k: risk_defer.refer(score, cap) for k, score in queues.items()}
            if cap == 20:
                if learned:
                    for method in ("patient", "constrained", "unconstrained"):
                        trials[method].append((queues[method], *losses))
                masks.update(atto=np.zeros(len(y), bool), dino=np.ones(len(y), bool))
            outcomes = {
                k: measure(y, student, teacher, sent) for k, sent in masks.items()
            }
            if learned:
                outcomes["uniform"] = uniform(y, student, teacher, cap)
            for name, row in outcomes.items():
                if (
                    cap == 20
                    and name in prior.METHODS
                    and {k: row[k] for k in enc.METRICS}
                    != expected.pop((site, arm, name, seed))
                ):
                    raise ValueError("Historical outcomes changed")
                # Standalone models are endpoints. Their actual capacities are 0 and 100.
                capacity = {"atto": 0, "dino": 100}.get(name, cap)
                blocks[str(capacity)][name].append(row)
                records.append(
                    {
                        "site": site,
                        "arm": arm,
                        "seed": seed,
                        "capacity": capacity,
                        "method": name,
                        **row,
                    }
                )
    result = {
        "rates": {
            c: {k: summarize(rows) for k, rows in methods.items()}
            for c, methods in blocks.items()
        }
    }
    if learned:
        paired = robust_metrics.paired(trials, y, "constrained", observed_only=True)
        block = result["rates"]["20"]
        for ref, metrics in paired.items():
            for k, v in metrics.items():
                key, denom = {
                    "severe_miss_rate": ("patient_misses", (y >= 3).sum()),
                    "overcall_rate": ("patient_overcalls", (y < 3).sum()),
                }.get(k, (k, 1))
                diff = (block["constrained"][key] - block[ref][key]) / denom
                np.testing.assert_allclose(diff, v["delta"], atol=1e-12)
        result["paired_20"] = paired
        result["checks"] = risk.decision(paired["patient"])
    return result


@torch.no_grad()
def evaluate():
    report = oof.study.read(OUTPUT / "routers.json")
    if report["config"] != risk_defer.CONFIG or report["source"] != oof.study.read(
        OUTPUT / "crossfit.json"
    ):
        raise ValueError("Changed training setup")
    models = {**enc.combine(study.load()), **kd.load(), **risk_kd.load()}
    for arm in ("consensus", *STUDENTS):
        for seed in mv.SEEDS:
            models[arm, seed, "dinov3"] = models["specific", seed, "dinov3"]
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    original = json.loads(patient_frozen.checked("multiview/training.json"))
    with (risk_kd.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        expected = {
            (r["site"], r["arm"], r["method"], int(r["seed"])): {
                k: float(r[k]) for k in enc.METRICS
            }
            for r in csv.DictReader(f)
            if r["arm"] in HISTORY
        }
    records, sites = [], {}
    for source in ("eyepacs", "tianjin"):
        entry = patient_data.load(source) if source == "eyepacs" else tianjin.load()
        for site in (source, source + "_strict"):
            mask = (
                entry["strict"]
                if site.endswith("_strict")
                else torch.ones_like(entry["strict"])
            )
            raw, y = external.subset(entry, 1, mask)
            inputs = {k: patient_frozen.expand(v, 1) for k, v in raw.items()}
            results = {
                arm: assess(
                    site,
                    arm,
                    inputs,
                    y.numpy(),
                    models,
                    records,
                    expected,
                    routers,
                    original,
                    report["students"],
                )
                for arm in HISTORY
            }
            sites[site] = {"sample": data.counts(y), "outcomes": results}
            print(site, len(y), flush=True)
    if expected:
        raise ValueError("Missing controls")
    passed = all(
        sites[k]["outcomes"][kd.PRIMARY]["checks"]["passes"]
        for k in ("eyepacs", "tianjin")
    )
    save_result(
        "comparison.json",
        {
            "passes": passed,
            "primary": kd.PRIMARY,
            "margin": risk.MARGIN,
            "sites": sites,
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
