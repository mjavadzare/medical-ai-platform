"""Compare five versus one alternating update and reproduce the earlier controls."""

import json

import torch

from modules.diabetic_retinopathy.evaluation.compare_grl import (
    PRIOR,
    replay,
    screen,
    study_data,
)
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    paired_intervals,
    stratified_indices,
)
from modules.diabetic_retinopathy.training.mitigation import ARMS, SEEDS
from modules.diabetic_retinopathy.training.train_grl import (
    ALTERNATING,
    EXPERIMENTS,
    MULTISTEP,
    OUTPUT,
    save_result,
)


def references(arm):
    base, steps = ALTERNATING[arm]
    control = base.split("_")[0] + "_control"
    refs = {"simultaneous": base, "zero": control, "prior": PRIOR}
    if steps == 5:
        refs["one"] = f"alt1_{base}"
    return refs


def assess(arm, methods):
    refs = references(arm)
    stat = methods[arm]["mean"]
    prior = methods[PRIOR]["mean"]
    checks = {
        name: screen(stat, methods[ref]["mean"], prior)
        for name, ref in refs.items()
        if name != "prior"
    }
    return {
        "references": refs,
        "better_than": {k: v["beats_control"] for k, v in checks.items()},
        "replacement": "one" in refs and all(v["replacement"] for v in checks.values()),
    }


def choose(methods):
    eligible = [name for name in ALTERNATING if methods[name]["replacement"]]
    return min(
        eligible, key=lambda name: methods[name]["mean"]["primary"], default=PRIOR
    )


def compare():
    torch.set_num_threads(1)
    train, views, y, digest = study_data()
    old = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    if (
        old["split_sha256"] != digest
        or old["selection"] != PRIOR
        or old["seeds"] != list(SEEDS)
        or old["partition"] != "val/primary"
    ):
        raise ValueError("Mismatched reference study")
    indices = stratified_indices(y)
    methods, samples = {}, {}
    for arm in (*ARMS, *EXPERIMENTS, *ALTERNATING):
        result, samples[arm] = replay(arm, train, views, y, indices, track_gap=True)
        stat = result["mean"]
        if arm not in ALTERNATING:
            if any(
                stat[key] != value for key, value in old["methods"][arm]["mean"].items()
            ):
                raise ValueError(f"Reference replay failed for {arm}")
            # Previous per-seed metrics are already published. Keep their means here.
            methods[arm] = {"mean": stat}
        else:
            methods[arm] = result
        print(
            arm,
            {
                k: round(stat[k], 5)
                for k in (
                    "macro_f1",
                    "primary",
                    "adversary",
                    "hidden_probe",
                    "probe_gap",
                )
                if k in stat
            },
            flush=True,
        )
    for arm in ALTERNATING:
        row = methods[arm]
        row.update(assess(arm, methods))
        row["paired_delta_95"] = {
            label: paired_intervals(samples[arm], samples[name])
            for label, name in row["references"].items()
        }
    selection = choose(methods)
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "eligible": int(views["original"]["eligible"].sum()),
            "seeds": SEEDS,
            "bootstrap_draws": DRAWS,
            "prior": PRIOR,
            "selection": selection,
            "methods": methods,
        },
        directory=MULTISTEP,
    )
    print("Retained for follow-up", selection)


if __name__ == "__main__":
    compare()
