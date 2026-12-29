"""Compare pre-specified whole-patient routers at matched DINOv3 capacity."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_hierarchy as history
from modules.diabetic_retinopathy.evaluation import compare_multiview as base
from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.evaluation.matched_referral import accept
from modules.diabetic_retinopathy.training import defer_oof as study
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

CONTROLS = ("atto", "dino", "confidence", "direct")


def transitions(a, b, sent):
    def col(key):
        j = hm.OUTCOMES.index(key)
        return a[:, j], b[:, j]

    conflict, _ = col("boundary_disagreement")
    miss, fallback = col("patient_misses")
    cost, replacement = col("patient_cost")
    return {
        "dino_patients": int(sent.sum()),
        "sent_conflicts": int((sent & (conflict == 1)).sum()),
        "repaired_misses": int((sent & (miss > fallback)).sum()),
        "introduced_misses": int((sent & (miss < fallback)).sum()),
        "lower_cost": int((sent & (cost > replacement)).sum()),
        "higher_cost": int((sent & (cost < replacement)).sum()),
    }


def evaluate_seed(y, atto, dino, models, seed, samples, *, matrices=None):
    scores = dr.scores(*atto, models)
    direct = accept(scores["direct"])
    a, b = [hm.losses(y, *hm.decisions(*pair)) for pair in (atto, dino)]
    gain = (a - b)[:, hm.OUTCOMES.index("patient_cost")]
    rows = []
    for name, score in {"atto": None, "dino": None, **scores}.items():
        if score is None:
            keep = np.full(len(y), name == "atto")
        else:
            keep = accept(score)
            samples[name].append((score, a, b))
        eye, p = history.route(atto, dino, keep, "raw")
        if matrices is not None:
            matrices[name].append(
                np.bincount(5 * y.max(1) + p, minlength=25).reshape(5, 5)
            )
        row = hm.measure(y, eye, p)
        row.update(method=name, seed=seed, **transitions(a, b, ~keep))
        row["new_vs_direct"] = int((direct & ~keep).sum())
        row["gain_added"] = float(gain[direct & ~keep].sum())
        row["gain_removed"] = float(gain[~direct & keep].sum())
        rows.append(row)
    return rows


def replay(rows):
    with (history.training.OUTPUT / "runs.csv").open(encoding="utf-8") as f:
        expected = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f)}
    count = 0
    for row in rows:
        name = row["method"]
        if name in CONTROLS:
            old = expected.pop(("original_" + name, row["seed"]))
            for key, value in old.items():
                if key in ("method", "referrals", "changed_referrals"):
                    continue
                if float(value) != row[key]:
                    raise ValueError(f"Changed {name} control for {key}")
            if name in ("direct", "confidence") and (
                int(old["referrals"]) != row["dino_patients"]
                or int(old["changed_referrals"]) != row["new_vs_direct"]
            ):
                raise ValueError("Changed control referrals")
            count += 1
    if count != len(CONTROLS) * len(mv.SEEDS):
        raise ValueError("Missing controls")
    return count


def compare(samples, means, candidate, references):
    def inputs(name):
        return tuple(np.stack(v) for v in zip(*samples[name], strict=True))

    paired = {}
    trial = inputs(candidate)
    n = trial[0].shape[1]
    for reference in references:
        changes = hm.paired(trial, inputs(reference))
        for key, item in changes.items():
            factor = (
                n
                if key
                in (
                    "boundary_disagreement",
                    "inconsistent",
                    "patient_misses",
                    "patient_overcalls",
                )
                else 1
            )
            np.testing.assert_allclose(
                item["delta"] * factor,
                means[candidate][key] - means[reference][key],
                atol=1e-12,
            )
        paired[reference] = changes
    return paired


@torch.no_grad()
def evaluate():
    reference, raw, grades = data.validation()
    y = grades.numpy()
    audit = oof.study.read(data.OUTPUT / "audit.json")
    prior = oof.study.read(data.OUTPUT / "training.json")
    trained = oof.study.read(study.OUTPUT / "routers.json")
    record = oof.study.read(study.OUTPUT / "crossfit.json")
    if (
        record != trained["crossfit"]
        or trained["alpha"] != dr.ALPHA
        or record["key"]["audit"] != audit
        or prior["audit"] != audit
        or prior["config"] != mv.CONFIG
        or record["key"]["config"] != mv.CONFIG
        or record["key"]["seeds"] != list(mv.SEEDS)
        or reference["sha256"] != audit["key"]["validation_sha256"]
        or len(y) != 100
        or data.counts(grades) != audit["key"]["validation"]
    ):
        raise ValueError("Changed cohort or training settings")
    rows, samples = [], defaultdict(list)
    for seed in mv.SEEDS:
        atto, dino = [
            base.predict(raw, audit, prior, name, "joint", seed)
            for name in data.ENCODERS
        ]
        models = trained["runs"][str(seed)]["models"]
        rows.extend(evaluate_seed(y, atto, dino, models, seed, samples))
    count = replay(rows)
    means = base.summarize(rows)
    report = {
        "validation": data.counts(grades),
        "replayed": count,
        "means": means,
        "paired_full_minus_reference": compare(
            samples, means, "full", ("direct", "eyes")
        ),
        "posthoc_patient_minus_direct": compare(samples, means, "patient", ("direct",))[
            "direct"
        ],
    }
    save_result("comparison.json", report, directory=study.OUTPUT)
    with (study.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(report["paired_full_minus_reference"]["direct"]["patient_cost"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
