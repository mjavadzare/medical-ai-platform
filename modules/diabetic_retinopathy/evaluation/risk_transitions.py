"""Post hoc paired analysis of changes across the severe grade boundary."""

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_patient_external as external
from modules.diabetic_retinopathy.evaluation import compare_robust as robust
from modules.diabetic_retinopathy.evaluation import (
    patient_data,
    patient_frozen,
    robust_metrics,
    tianjin,
)
from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, risk_kd
from modules.diabetic_retinopathy.training.train_grl import save_result


def transitions(before, after, y, draws=2000):
    if (
        before.shape != after.shape
        or before.ndim != 2
        or before.shape[1] != len(y)
        or before.dtype != bool
        or after.dtype != bool
    ):
        raise ValueError("Expected aligned seed by patient decisions")
    high = y >= 3
    result = {}
    for name, mask in (("overcall_rate", ~high), ("severe_miss_rate", high)):
        if not mask.any():
            raise ValueError("Both severity groups required")
        old = (before != high) & mask
        new = (after != high) & mask
        fixed = old & ~new
        introduced = new & ~old
        delta = (introduced.astype(float) - fixed).mean(0)
        n = int(mask.sum())
        samples = np.concatenate(
            [
                delta[ix].sum(1) / n
                for ix in robust_metrics.resamples(y, draws, observed_only=True)
            ]
        )
        result[name] = {
            "n": n,
            "fixed": float(fixed.sum(1).mean()),
            "introduced": float(introduced.sum(1).mean()),
            "unchanged_errors": float((old & new).sum(1).mean()),
            "delta": float(delta.sum() / n),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return result


def analyze(entry, site, models, previous):
    mask = (
        entry["strict"]
        if site.endswith("_strict")
        else torch.ones_like(entry["strict"])
    )
    raw, grades = external.subset(entry, 1, mask)
    y = grades.amax(1).numpy()
    x = patient_frozen.expand(raw["convnextv2"], 1)

    def predictions(arm):
        return np.stack(
            [
                robust.predict(x, *models[arm, seed, "convnextv2"])[1].argmax(1) >= 3
                for seed in mv.SEEDS
            ]
        )

    before = predictions(kd.PRIMARY)
    results = {}
    for arm in risk_kd.LIMITS:
        changes = transitions(before, predictions(arm), y)
        for key, metric in [
            ("overcall_rate", "patient_overcalls"),
            ("severe_miss_rate", "patient_misses"),
        ]:
            r = changes[key]
            for name, count in [(kd.PRIMARY, r["fixed"]), (arm, r["introduced"])]:
                np.testing.assert_allclose(
                    count + r["unchanged_errors"],
                    previous["outcomes"][name]["atto"][metric],
                    atol=1e-12,
                )
            if arm == risk_kd.PRIMARY:
                reference = previous["joint_minus_combined"]["atto"][key]
                np.testing.assert_allclose(r["ci95"], reference["ci95"], atol=1e-12)
        results[arm] = changes
    return results


@torch.no_grad()
def evaluate():
    models = {**kd.load(), **risk_kd.load()}
    previous = oof.study.read(risk_kd.OUTPUT / "comparison.json")["sites"]
    results = {}
    for source in ("eyepacs", "tianjin"):
        entry = patient_data.load(source) if source == "eyepacs" else tianjin.load()
        for site in (source, source + "_strict"):
            results[site] = analyze(entry, site, models, previous[site])
    save_result(
        "transitions.json",
        {"post_hoc": True, "reference": kd.PRIMARY, "sites": results},
        directory=risk_kd.OUTPUT,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
