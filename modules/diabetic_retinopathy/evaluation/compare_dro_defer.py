"""Evaluate source-frozen policies at matched patient referral budgets."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_kd as grading
from modules.diabetic_retinopathy.evaluation import compare_risk_defer as prior
from modules.diabetic_retinopathy.evaluation import dro_metrics as metrics
from modules.diabetic_retinopathy.evaluation import (
    odir,
    patient_data,
    patient_frozen,
    tianjin,
)
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import dro_defer as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = "joint"
DRAWS = 2000
SOURCES = {
    "eyepacs": lambda: patient_data.load("eyepacs"),
    "tianjin": tianjin.load,
    "odir": odir.load,
}


def outcomes(y, a, b, queues, cap):
    masks = {k: risk.refer(v, cap) for k, v in queues.items()}
    if cap == 20:
        masks.update(atto=np.zeros(len(y), bool), dino=np.ones(len(y), bool))
    base = metrics.terms(y, a)
    change = metrics.terms(y, b) - base
    norm = metrics.denominator(y)
    if "dro" in queues:
        masks["uniform"] = np.full(len(y), risk.budget(len(y), cap) / len(y))
    result = {}
    for key, mask in masks.items():
        row = (
            prior.uniform(y, a, b, cap)
            if key == "uniform"
            else prior.measure(y, a, b, mask)
        )
        values = (base + change * mask[:, None]).sum(0) / norm
        np.testing.assert_allclose(row["patient_cost"], values[0], atol=1e-12)
        result[key] = {
            **row,
            **dict(zip(metrics.METRICS[1:-1], values[1:].tolist(), strict=True)),
        }
    return result, base, change


def aggregate(rows):
    summary = prior.summarize(rows)
    summary["worst"] = max(summary[k] for k in metrics.BANDS)
    return summary


def referral_queues(a, seed, routers, fitted, policy):
    """Produce historical scores from Atto alone, before any access to labels."""
    old = dr.scores(*a, routers[str(seed)]["models"])
    if fitted:
        parts = risk.components(*a, fitted["models"][str(seed)])
    for cap in risk.CAPACITIES if fitted else (20,):
        queues = {k: old[k] for k in ("patient", "direct")}
        if fitted:
            queues.update(confidence=old["confidence"], unconstrained=parts[:, 0])
            for name in ("constrained", "mean_grid", "dro"):
                queues[name] = risk.score(parts, policy[str(cap)][name]["weights"])
        yield cap, queues


def assess(site, arm, forecasts, y, routers, fitted, policy, records):
    blocks = defaultdict(lambda: defaultdict(list))
    trials = []
    historical = []
    for seed, (a, b) in zip(mv.SEEDS, forecasts, strict=True):
        for cap, queues in referral_queues(a, seed, routers, fitted, policy):
            rows, base, change = outcomes(
                y, a[1].argmax(1), b[1].argmax(1), queues, cap
            )
            if cap == 20 and fitted:
                trials.append((queues["dro"], queues["constrained"], base, change))
                if arm == PRIMARY and site in ("odir", "odir_strict"):
                    historical.append(
                        (queues["constrained"], queues["patient"], base, change)
                    )
            for name, row in rows.items():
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
    rates = {
        c: {k: aggregate(rows) for k, rows in methods.items()}
        for c, methods in blocks.items()
    }
    result = {"rates": rates}
    if trials:
        delta = metrics.paired(y, trials, DRAWS)
        for key, estimate in delta.items():
            diff = rates["20"]["dro"][key] - rates["20"]["constrained"][key]
            np.testing.assert_allclose(estimate["delta"], diff, atol=1e-12)
        result.update(
            paired_20=delta, checks=metrics.decision(delta, prior.risk.MARGIN)
        )
    if historical:
        # Exploratory replication of the preceding study on the new cohort.
        delta = metrics.paired(y, historical, DRAWS)
        result["historical_20"] = {
            "constrained_minus_patient": delta,
            "checks": prior.risk.decision(delta),
        }
    return result


def replay(records):
    def key(row):
        return tuple(str(row[k]) for k in ("site", "arm", "seed", "capacity", "method"))

    index = {key(row): row for row in records}
    if len(index) != len(records):
        raise ValueError("Duplicate result")
    with (prior.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        old = list(csv.DictReader(f))
    for row in old:
        current = index[key(row)]
        for k in (*prior.enc.METRICS, "coverage", "retained_error"):
            if current[k] != (float(row[k]) if row[k] else None):
                raise ValueError("Changed historical results")
    return len(old)


def frozen_forecasts():
    """Stream the same screened and matched grader outputs to paired studies."""
    for _, record in frozen_batches():
        yield record


def frozen_batches(arms=prior.HISTORY, *, sources=None):
    """Keep the screened features in the exact order of their grader outputs."""
    trained = oof.study.read(prior.OUTPUT / "routers.json")
    frozen = oof.study.read(study.OUTPUT / "policies.json")
    if (
        frozen["config"] != study.CONFIG
        or frozen["prior_sha256"] != study.fingerprint()
    ):
        raise ValueError("Changed source policies")
    models = {
        **prior.enc.combine(prior.study.load()),
        **prior.kd.load(),
        **prior.risk_kd.load(),
    }
    for arm in ("consensus", *prior.STUDENTS):
        for seed in mv.SEEDS:
            models[arm, seed, "dinov3"] = models["specific", seed, "dinov3"]
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    original = json.loads(patient_frozen.checked("multiview/training.json"))
    for source, loader in (SOURCES if sources is None else sources).items():
        entry = loader()
        for site in (source, source + "_strict"):
            mask = (
                entry["strict"]
                if site.endswith("_strict")
                else torch.ones_like(entry["strict"])
            )
            raw, grades = prior.external.subset(entry, 1, mask)
            inputs = {k: patient_frozen.expand(v, 1) for k, v in raw.items()}
            for arm in arms:
                forecasts = [
                    grading.predict(inputs, models, original, arm, seed)
                    for seed in mv.SEEDS
                ]
                yield raw, (
                    site,
                    grades,
                    arm,
                    forecasts,
                    routers,
                    trained["students"].get(arm),
                    frozen["policies"].get(arm),
                )


@torch.no_grad()
def evaluate():
    records, sites = [], {}
    for site, grades, arm, forecasts, routers, fitted, policy in frozen_forecasts():
        if site not in sites:
            sites[site] = {"sample": data.counts(grades), "outcomes": {}}
        result = assess(
            site,
            arm,
            forecasts,
            grades.numpy().max(1),
            routers,
            fitted,
            policy,
            records,
        )
        sites[site]["outcomes"][arm] = result
        if arm == PRIMARY:
            print(site, len(grades), result["checks"], flush=True)
    report = {
        "primary": PRIMARY,
        "draws": DRAWS,
        "replayed": replay(records),
        "passes": all(
            sites[k]["outcomes"][PRIMARY]["checks"]["passes"] for k in SOURCES
        ),
        "margin": prior.risk.MARGIN,
        "sites": sites,
    }
    save_result("comparison.json", report, directory=study.OUTPUT)
    with (study.OUTPUT / "runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
