"""Measure whether training constraints transfer to hard patient decisions."""

import csv
import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_kd as previous
from modules.diabetic_retinopathy.evaluation import compare_encoders as enc
from modules.diabetic_retinopathy.evaluation import compare_robust as robust
from modules.diabetic_retinopathy.evaluation import (
    patient_data,
    patient_frozen,
    tianjin,
)
from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import encoder_specific as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, risk_kd
from modules.diabetic_retinopathy.training.train_grl import save_result

CONTROLS = (*previous.CONTROLS, *kd.ARMS)
MARGIN = 0.02
CONTRAST = f"{risk_kd.PRIMARY}_minus_{kd.PRIMARY}"


def diagnostics(p, q, y):
    metrics = previous.transfer(p, q, y)
    risk = p[:, 3:].sum(1)
    error = risk - (y >= 3)
    # Ten equal-width bins, with the rightmost bin including 1.
    bins = np.minimum((10 * risk).astype(int), 9)
    metrics["severe_ece"] = float(
        np.abs(np.bincount(bins, weights=error)).sum() / len(y)
    )
    metrics["severe_brier"] = float(np.square(error).mean())
    return metrics


def decision(deltas):
    fewer = deltas["overcall_rate"]["ci95"][1] < 0
    preserves = deltas["severe_miss_rate"]["ci95"][1] <= MARGIN
    return {
        "fewer_overcalls": fewer,
        "miss_limit": preserves,
        "passes": fewer and preserves,
    }


def check_reference(block, old):
    if block["sample"] != old["sample"] or block["budget"] != old["budget"]:
        raise ValueError("Different screening or capacity")
    for arm in CONTROLS:
        new = block["outcomes"][arm]
        for method, metrics in old["outcomes"][arm].items():
            if method == "transfer":
                if any(new[method][k] != v for k, v in metrics.items()):
                    raise ValueError("Changed transfer metrics")
            elif new[method] != metrics:
                raise ValueError("Changed control summary")


@torch.no_grad()
def evaluate():
    models = {
        **robust.load_models(),
        **enc.combine(study.load()),
        **kd.load(),
        **risk_kd.load(),
    }
    for arm in (*kd.ARMS, *risk_kd.LIMITS):
        for seed in mv.SEEDS:
            models[arm, seed, "dinov3"] = models["specific", seed, "dinov3"]
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    original = json.loads(patient_frozen.checked("multiview/training.json"))
    prior = oof.study.read(previous.OUTPUT / "comparison.json")["sites"]
    with (previous.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        expected = {
            (r["site"], r["arm"], r["method"], int(r["seed"])): {
                k: float(r[k]) for k in enc.METRICS
            }
            for r in csv.DictReader(f)
        }
    records, sites = [], {}
    for source in ("eyepacs", "tianjin"):
        entry = patient_data.load(source) if source == "eyepacs" else tianjin.load()
        for site in (source, source + "_strict"):
            block = previous.analyze(
                site,
                entry,
                models,
                routers,
                original,
                expected,
                records,
                controls=CONTROLS,
                arms=risk_kd.LIMITS,
                candidate=risk_kd.PRIMARY,
                reference=kd.PRIMARY,
                diagnostics=diagnostics,
            )
            check_reference(block, prior[site])
            block["checks"] = decision(block[CONTRAST]["atto"])
            sites[site] = block
    if expected:
        raise ValueError("Not all references replayed")
    passed = all(sites[k]["checks"]["passes"] for k in ("eyepacs", "tianjin"))
    save_result(
        "comparison.json",
        {
            "config": risk_kd.CONFIG,
            "miss_margin": MARGIN,
            "passes": passed,
            "sites": sites,
        },
        directory=risk_kd.OUTPUT,
    )
    with (risk_kd.OUTPUT / "runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
