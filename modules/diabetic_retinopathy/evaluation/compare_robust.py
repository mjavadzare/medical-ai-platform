"""Compare robust heads and historical routing policies without refitting on targets."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_failure as old
from modules.diabetic_retinopathy.evaluation import patient_frozen as frozen
from modules.diabetic_retinopathy.evaluation import robust_metrics as metrics
from modules.diabetic_retinopathy.evaluation import robust_stress as stress
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import robust_data as banks
from modules.diabetic_retinopathy.training import train_robust as train
from modules.diabetic_retinopathy.training.train_grl import save_result

SITES = ("eyepacs", "eyepacs_strict", "both", "field1", "field2")


def cohorts(previous):
    for name, raw, y, fields in old.cohorts():
        if name in SITES:
            yield name, raw, y, fields
    _, _, y = data.validation()
    for variant in stress.KINDS:
        raw = stress.load(variant, previous, len(y) * 4)
        for field in ("field1", "field2"):
            yield (
                variant + "_" + field,
                {k: old.select(v, old.VIEWS[field]) for k, v in raw.items()},
                y,
                1,
            )


def load_models():
    record = oof.study.read(banks.OUTPUT / "training.json")
    features = oof.study.read(banks.OUTPUT / "features.json")
    original = json.loads(frozen.checked("multiview/training.json"))
    if (
        record["config"] != train.CONFIG
        or features != record["features"]
        or features["audit"] != original["audit"]
        or features["settings"] != banks.SETTINGS
    ):
        raise ValueError("Mismatched training records")
    models = {}
    for arm in train.ARMS:
        for seed in mv.SEEDS:
            for name in data.ENCODERS:
                key = f"{name}_{arm}_{seed}"
                state = train.restore(features, name, arm, seed)
                if train.fingerprint(*state) != record["runs"][key]:
                    raise ValueError("Changed model or normalization")
                models[arm, seed, name] = state
    return models


def predict(x, model, mu, scale):
    inputs = ((x - mu) / scale).reshape(-1, 2, 2, len(mu))
    return tuple(v.double().softmax(-1).numpy() for v in model(inputs))


def score(raw, y, fields, models, routers, arm):
    inputs = {name: frozen.expand(raw[name], fields) for name in data.ENCODERS}
    matrices, samples = defaultdict(list), defaultdict(list)
    rows = []
    for seed in mv.SEEDS:
        a, b = [
            predict(inputs[name], *models[arm, seed, name]) for name in data.ENCODERS
        ]
        block = frozen.prior.evaluate_seed(
            y.numpy(),
            a,
            b,
            routers[str(seed)]["models"],
            seed,
            samples,
            matrices=matrices,
        )
        for row in block:
            matrix = matrices[row["method"]][-1]
            row["zero_recall"] = float(matrix[0, 0] / matrix[0].sum())
        rows.extend(block)
    return rows, samples, {k: np.mean(v, axis=0).tolist() for k, v in matrices.items()}


def check(site, means, confusion, prior, previous):
    if site in SITES:
        if means != prior[site]["means"] or confusion != prior[site]["confusion"]:
            raise ValueError("Changed clean control")
    else:
        variant, field = site.rsplit("_", 1)
        if means != previous["variants"][variant][field]:
            raise ValueError("Changed stress control")


def analyze(site, raw, y, fields, models, routers, prior, previous, results):
    outcomes = {}
    samples = {}
    truth = y.amax(1).numpy()
    for arm in ("original", *train.ARMS):
        rows, trial, confusion = (
            old.score(raw, y, fields)
            if arm == "original"
            else score(raw, y, fields, models, routers, arm)
        )
        means = frozen.prior.base.summarize(rows)
        if arm == "original":
            check(site, means, confusion, prior, previous)
        outcomes[arm] = {"means": means, "grade_zero": old.zero_errors(trial, truth)}
        if site in SITES:
            outcomes[arm]["confusion"] = confusion
        results.extend({"site": site, "arm": arm, **r} for r in rows)
        if arm in ("original", train.PRIMARY, "mixture", "geometry"):
            samples[arm] = trial["patient"]
    report = {"sample": data.counts(y), "outcomes": outcomes}
    if site in SITES:
        report["paired_consistent_minus"] = metrics.paired(
            {k: v for k, v in samples.items() if k != "geometry"}, truth, train.PRIMARY
        )
    if site in old.TARGETS:
        report["posthoc_geometry_minus"] = metrics.paired(
            {k: v for k, v in samples.items() if k != "mixture"}, truth, "geometry"
        )
    print("Evaluated", site, flush=True)
    return report


@torch.no_grad()
def evaluate():
    models = load_models()
    routers = json.loads(frozen.checked("disagreement/routers.json"))["runs"]
    prior = oof.study.read(old.frames.OUTPUT / "comparison.json")["cohorts"]
    previous = oof.study.read(old.frames.OUTPUT / "stress.json")
    results = []
    reports = {
        name: analyze(name, raw, y, fields, models, routers, prior, previous, results)
        for name, raw, y, fields in cohorts(previous)
    }
    for group, filename in ((True, "comparison"), (False, "stress")):
        block = {k: v for k, v in reports.items() if (k in SITES) == group}
        save_result(
            filename + ".json",
            {"config": train.CONFIG, "locks": frozen.LOCK, "sites": block},
            directory=banks.OUTPUT,
        )
        with (banks.OUTPUT / (filename + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in results if row["site"] in block)
    print("Evaluated", len(results), "rows")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
