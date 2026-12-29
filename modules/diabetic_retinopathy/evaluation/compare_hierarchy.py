"""Consistency, grade error and referral at a fixed 20-patient budget."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_multiview as base
from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.evaluation.matched_referral import accept
from modules.diabetic_retinopathy.training import hierarchy as h
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_hierarchy as training
from modules.diabetic_retinopathy.training.train_grl import save_result


def predict(raw, record, name, arm, seed):
    model, mu, scale = training.restore(record["audit"], name, arm, seed)
    if training.fingerprint(model) != record["runs"][f"{name}_{arm}_{seed}"]["weights"]:
        raise ValueError("Changed hierarchy head")
    x = ((raw[name] - mu) / scale).reshape(-1, 2, 2, len(mu))
    return tuple(z.double().softmax(-1).numpy() for z in model(x))


def replay(raw, y, audit, prior):
    with (data.OUTPUT / "runs.csv").open(encoding="utf-8") as f:
        expected = {(r["method"], r["seed"]): r for r in csv.DictReader(f)}
    count = 0
    for name, seed, eyes, patient, views, people in base.predictions(raw, audit, prior):
        row = expected.pop((name, str(seed or "")))
        stats, _ = base.metrics.evaluate(y, eyes, patient)
        stats.update(dino_views=views, dino_patients=people)
        if any(float(row[k]) != v for k, v in stats.items()):
            raise ValueError("Changed multi-view control")
        count += 1
    if expected:
        raise ValueError("Missing multi-view controls")
    return count


def route(a, b, keep, decoder):
    p, q = [
        np.where(keep.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)
        for x, y in zip(a, b, strict=True)
    ]
    return hm.decisions(p, q, decoder)


def evaluate_seed(seed, y, raw, prior, record, rows, samples):
    audit = record["audit"]
    atto, dino = data.ENCODERS
    original = [
        base.predict(raw, audit, prior, name, "joint", seed) for name in data.ENCODERS
    ]
    old_keep = accept(hm.priority(original[0][1], "direct"))

    def collect(name, eye, patient, keep=None):
        row = hm.measure(y, eye, patient)
        row.update(
            method=name,
            seed=seed,
            referrals=int((~keep).sum()) if keep is not None else 0,
            changed_referrals=int((old_keep & ~keep).sum()) if keep is not None else 0,
        )
        rows.append(row)

    for arm in ("original", *h.ARMS):
        a, b = (
            original
            if arm == "original"
            else [predict(raw, record, name, arm, seed) for name in (atto, dino)]
        )
        eyes_a, pat_a = hm.decisions(*a)
        eyes_b, pat_b = hm.decisions(*b)
        collect(arm + "_atto", eyes_a, pat_a)
        collect(arm + "_dino", eyes_b, pat_b)
        priority = hm.priority(a[1], "direct")
        direct = accept(priority)
        samples[arm].append(
            (priority, hm.losses(y, eyes_a, pat_a), hm.losses(y, eyes_b, pat_b))
        )
        for label, keep in (
            ("direct", direct),
            ("fixed", old_keep),
            ("confidence", accept(hm.priority(a[1], "confidence"))),
        ):
            collect(arm + "_" + label, *route(a, b, keep, "raw"), keep)
        if arm in ("original", h.PRIMARY):
            for decoder in ("max", "map"):
                collect(arm + "_" + decoder, *route(a, b, direct, decoder), direct)


@torch.no_grad()
def evaluate():
    reference, raw, grades = data.validation()
    y = grades.numpy()
    record = oof.study.read(training.OUTPUT / "training.json")
    audit = oof.study.read(data.OUTPUT / "audit.json")
    prior = oof.study.read(data.OUTPUT / "training.json")
    if (
        record["audit"] != audit
        or prior["audit"] != audit
        or reference["sha256"] != audit["key"]["validation_sha256"]
        or record["config"] != mv.CONFIG
        or record["arms"] != {k: list(v) for k, v in h.ARMS.items()}
    ):
        raise ValueError("Changed cohort or settings")
    count = replay(raw, y, audit, prior)
    rows, samples = [], defaultdict(list)
    for seed in mv.SEEDS:
        evaluate_seed(seed, y, raw, prior, record, rows, samples)
    means = base.summarize(rows)
    historical = oof.study.read(data.OUTPUT / "comparison.json")["means"]
    for current, previous in (
        ("direct", "route_direct"),
        ("confidence", "route_confidence"),
        ("atto", "convnextv2_joint"),
        ("dino", "dinov3_joint"),
    ):
        for k, v in historical[previous].items():
            if not k.startswith("dino_") and means["original_" + current][k] != v:
                raise ValueError("Changed baseline")
    inputs = {
        arm: tuple(np.stack(v) for v in zip(*runs, strict=True))
        for arm, runs in samples.items()
    }
    paired = {}
    for arm in h.ARMS:
        changes = hm.paired(inputs[arm], inputs["original"])
        for key, item in changes.items():
            scale = (
                len(y)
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
                item["delta"] * scale,
                means[arm + "_direct"][key] - means["original_direct"][key],
                atol=1e-12,
            )
        paired[arm] = changes
    report = {
        "validation": audit["key"]["validation"],
        "replayed": count,
        "means": means,
        "paired_direct_rates": paired,
    }
    save_result("comparison.json", report, directory=training.OUTPUT)
    with (training.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Replayed",
        count,
        "new rows",
        len(rows),
        paired[h.PRIMARY]["boundary_disagreement"],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
