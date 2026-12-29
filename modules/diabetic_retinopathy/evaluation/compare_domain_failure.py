"""Ablate fields within DeepDRiD patients, then compare against frozen EyePACS results."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_patient_external as old
from modules.diabetic_retinopathy.evaluation import patient_frozen as frozen
from modules.diabetic_retinopathy.evaluation import shift_images as frames
from modules.diabetic_retinopathy.evaluation import shift_metrics as stats
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

VIEWS = {
    "field1": (0, 0),
    "field2": (1, 1),
    "left1_right2": (0, 1),
    "left2_right1": (1, 0),
}
TARGETS = ("eyepacs", "eyepacs_strict")


def select(x, pair):
    if x.ndim != 2 or len(x) % 4 or pair not in VIEWS.values():
        raise ValueError("Expected ordered bilateral images and two view indices")
    eyes = x.reshape(-1, 2, 2, x.shape[-1])
    return eyes[:, [0, 1], list(pair)].flatten(0, 1)


def cohorts():
    _, raw, y = data.validation()
    yield "both", raw, y, 2
    for name, pair in VIEWS.items():
        yield name, {k: select(raw[k], pair) for k in data.ENCODERS}, y, 1
    entry = old.cohort.load("eyepacs")
    for name in TARGETS:
        mask = (
            entry["strict"]
            if name.endswith("strict")
            else torch.ones_like(entry["strict"])
        )
        raw, y = old.subset(entry, 1, mask)
        yield name, raw, y, 1


def zero_errors(samples, y):
    # Both standalone decisions are available offline, regardless of the referral.
    z = y == 0
    a, b = [
        np.stack([s[k][z, stats.ERROR] for s in samples["patient"]]).astype(bool)
        for k in (1, 2)
    ]
    return {
        "both_wrong": float((a & b).mean()),
        "atto_only_wrong": float((a & ~b).mean()),
        "dino_only_wrong": float((~a & b).mean()),
        "both_correct": float((~a & ~b).mean()),
    }


def replay(name, rows, matrices, prior_matrices):
    orig = name == "both"
    root = old.prior.study.OUTPUT if orig else old.cohort.OUTPUT
    with (root / "runs.csv").open(encoding="utf-8") as f:
        records = [r for r in csv.DictReader(f) if orig or r["cohort"] == name]
    for r, expected in zip(rows, records, strict=True):
        # The new per-seed grade-zero recall has no column in the older CSV.
        if {k: v for k, v in r.items() if k != "zero_recall"} != {
            k: v if k == "method" else float(v)
            for k, v in expected.items()
            if k != "cohort"
        }:
            raise ValueError("Historical row mismatch")
    if matrices != prior_matrices["deepdrid" if orig else name]:
        raise ValueError("Historical grade matrix mismatch")
    return len(rows)


def score(raw, y, fields):
    matrices = defaultdict(list)
    rows, samples = frozen.evaluate(raw, y, fields, matrices=matrices)
    for row in rows:
        index = frozen.mv.SEEDS.index(row["seed"])
        matrix = matrices[row["method"]][index]
        row["zero_recall"] = float(matrix[0, 0] / matrix[0].sum())
    avg = {k: np.mean(v, axis=0).tolist() for k, v in matrices.items()}
    return rows, samples, avg


def evaluate():
    previous = oof.study.read(old.cohort.OUTPUT / "confusion.json")
    cohorts_out, labels, trials = {}, {}, {}
    runs = []
    count = 0
    for name, raw, y, fields in cohorts():
        rows, samples, avg = score(raw, y, fields)
        truth = y.amax(1).numpy()
        if name not in VIEWS:
            count += replay(name, rows, avg, previous)
        if name in ("both", "field1", "field2", *TARGETS):
            labels[name] = truth
            trials[name] = samples
        for row in rows:
            runs.append({"cohort": name, **row})
        cohorts_out[name] = {
            "sample": data.counts(y),
            "means": old.prior.base.summarize(rows),
            "confusion": avg,
            "grade_zero": zero_errors(samples, truth),
        }
    print("Matched", count, "historical runs. Resampling...", flush=True)
    decomposition = {}
    for name in TARGETS:
        decomposition[name] = {}
        for method in cohorts_out[name]["means"]:
            both, left, right, target = [
                np.array(cohorts_out[k]["confusion"][method])
                for k in ("both", "field1", "field2", name)
            ]
            decomposition[name][method] = stats.decompose(
                both, (left + right) / 2, target
            )

    changes = stats.bootstrap(trials, labels)
    save_result(
        "comparison.json",
        {
            "replayed": count,
            "cohorts": cohorts_out,
            "decomposition": decomposition,
            "bootstrap": changes,
        },
        directory=frames.OUTPUT,
    )
    with (frames.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    print(changes["patient"]["field_change"]["zero_recall"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
