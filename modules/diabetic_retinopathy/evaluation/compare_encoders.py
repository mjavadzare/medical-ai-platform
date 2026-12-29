"""Replay historical controls and cross the two training schedules at fixed capacity."""

import csv
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_patient_external as external
from modules.diabetic_retinopathy.evaluation import compare_robust as prior
from modules.diabetic_retinopathy.evaluation import (
    patient_data,
    patient_frozen,
    robust_metrics,
    tianjin,
)
from modules.diabetic_retinopathy.training import encoder_specific as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

PLANS = {
    "specific": ["frame", "filter"],
    "swapped": ["filter", "frame"],
    "both_frame": ["frame", "frame"],
    "both_filter": ["filter", "filter"],
}
CONTROLS = ("original", *prior.train.ARMS)
METRICS = (
    "patient_error",
    "zero_recall",
    "patient_mae",
    "patient_cost",
    "patient_misses",
    "patient_overcalls",
    "dino_patients",
)


def combine(heads):
    if data.ENCODERS != ("convnextv2", "dinov3"):
        raise ValueError("Unexpected encoder order")
    return {
        (arm, seed, name): heads[schedule, seed, name]
        for arm, plan in PLANS.items()
        for name, schedule in zip(data.ENCODERS, plan, strict=True)
        for seed in mv.SEEDS
    }


def analyze(site, entry, models, routers, results, previous):
    mask = (
        entry["strict"]
        if site.endswith("_strict")
        else torch.ones_like(entry["strict"])
    )
    raw, y = external.subset(entry, 1, mask)
    truth = y.amax(1).numpy()
    n = len(y)
    budget = n - n * 4 // 5
    outcomes = {}
    trials = {}
    for arm in (*CONTROLS, *PLANS):
        rows, samples, matrices = (
            prior.old.score(raw, y, 1)
            if arm == "original"
            else prior.score(raw, y, 1, models, routers, arm)
        )
        means = patient_frozen.prior.base.summarize(rows)
        if site.startswith("eyepacs") and arm in CONTROLS:
            expected = previous[site]["outcomes"][arm]
            if means != expected["means"] or matrices != expected["confusion"]:
                raise ValueError("Changed historical EyePACS control")
        # Filenames do not imply laterality. Retain only patient-level outcomes.
        outcomes[arm] = {
            method: {k: v[k] for k in METRICS} for method, v in means.items()
        }
        outcomes[arm]["patient_confusion"] = matrices["patient"]
        for row in rows:
            if row["dino_patients"] != {"atto": 0, "dino": n}.get(
                row["method"], budget
            ):
                raise ValueError("Changed workload")
            results.append(
                {
                    "site": site,
                    "arm": arm,
                    **{k: row[k] for k in ("method", "seed", *METRICS)},
                }
            )
        if arm in (*PLANS, "original", "geometry", "consistent"):
            trials[arm] = samples["patient"]
    intervals = robust_metrics.paired(trials, truth, "specific", observed_only=True)
    for arm, metrics in intervals.items():
        for key in ("patient_cost", "zero_recall", "patient_error"):
            diff = outcomes["specific"]["patient"][key] - outcomes[arm]["patient"][key]
            np.testing.assert_allclose(metrics[key]["delta"], diff, atol=1e-12)
    print(site, n, budget, flush=True)
    return {
        "sample": data.counts(y),
        "budget": budget,
        "outcomes": outcomes,
        "specific_minus": intervals,
    }


@torch.no_grad()
def evaluate(source):
    entry = {"eyepacs": lambda: patient_data.load("eyepacs"), "tianjin": tianjin.load}[
        source
    ]()
    models = {**prior.load_models(), **combine(study.load())}
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    previous = oof.study.read(prior.banks.OUTPUT / "comparison.json")["sites"]
    results = []
    sites = {
        site: analyze(site, entry, models, routers, results, previous)
        for site in (source, source + "_strict")
    }
    save_result(
        source + ".json", {"plans": PLANS, "sites": sites}, directory=study.OUTPUT
    )
    with (study.OUTPUT / (source + ".csv")).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        for source in ("eyepacs", "tianjin"):
            evaluate(source)
