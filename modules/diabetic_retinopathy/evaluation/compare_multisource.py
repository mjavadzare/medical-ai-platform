"""Paired comparisons on both untouched target cohorts."""

import csv

import numpy as np
import torch
from sklearn.metrics import f1_score

from modules.diabetic_retinopathy.evaluation import external_validation as ext
from modules.diabetic_retinopathy.evaluation import multisource_targets as targets
from modules.diabetic_retinopathy.evaluation.compare_domain_generalization import (
    verify_run,
)
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    paired_intervals,
    stratified_indices,
)
from modules.diabetic_retinopathy.evaluation.external_controls import (
    classification,
    decisions,
    reference,
)
from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.domain_generalization import project
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict
from modules.diabetic_retinopathy.training.multisource_data import OUTPUT, audit
from modules.diabetic_retinopathy.training.train_foundation import transform
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = ("resnet50_multi_dro", "dro_plain_05")
PAIRS = [
    PRIMARY,
    ("dinov3_cls_multi_dro", "dinov3_cls_identity_dro_plain_05"),
    ("resnet50_multi_pool", "baseline"),
    ("dinov3_cls_multi_pool", "dinov3_cls_baseline"),
    *[
        (f"{e}_multi_{a}", f"{e}_multi_pool")
        for e in dg.ENCODERS
        for a in multi.ARMS
        if a != "pool"
    ],
]


def replay(frames, digest, inputs, locks, source, previous):
    y = torch.tensor(frames["train"].diagnosis.to_numpy()).long()
    val_y = frames["val"].diagnosis.to_numpy()
    for name, seed, encoder, head, stats, p in ext.frozen_heads(frames, digest):
        if encoder in dg.ENCODERS:
            cuts = ext.verify_cutoffs(locks[name], encoder, seed, val_y, p)
            z = transform({"original": inputs[encoder]}, stats)["original"]
            yield name, seed, cuts, predict(head, z)
    for name, config, _, _, val, basis in dg.source_inputs(frames, digest, y):
        e = config["encoder"]
        if config["projection"] == "identity" and config["recipe"] == "baseline":
            key = {
                "aptos": config["key"],
                "idrid": audit()["all_rgb_sha256"],
                "encoder": e,
            }
            for arm in multi.ARMS:
                trial = f"{e}_multi_{arm}"
                record = source["methods"][trial]
                if record["key"] != key:
                    raise ValueError("Unexpected multi-source features")
                for seed, run in zip(SEEDS, record["runs"], strict=True):
                    head = multi.restore(trial, seed, key, inputs[e].size(1))
                    p = predict(head, val["original"])
                    cuts = verify_run(run, seed, val_y, p)
                    yield trial, seed, cuts, predict(head, inputs[e])
        if name in dg.CONTROLS:
            continue
        record = previous["methods"][name]
        if record["spec"] != config or record["rank"] != basis.size(1):
            raise ValueError("Unexpected DG features")
        z = project(inputs[e], basis)
        for seed, run in zip(SEEDS, record["runs"], strict=True):
            head = dg.restore(dg.CACHE / f"{name}_{seed}.pt", config, seed, basis)
            cuts = verify_run(run, seed, val_y, predict(head, val["original"]))
            yield name, seed, cuts, predict(head, z)


def internal(study, locks, source, previous):
    results = {
        k: study["methods"][k]["mean"]["macro_f1"]
        for k, v in locks.items()
        if v["readout"] in dg.ENCODERS
    }
    for report in (source, previous):
        for name, record in report["methods"].items():
            if name not in dg.CONTROLS:
                if name in results:
                    raise ValueError("Duplicate method")
                results[name] = record["mean"]["macro_f1"]
    return results


def score(y, width, sensitivity, p, cuts):
    metrics = {**classification(y, p, width), **decisions(y, p, cuts)}
    if np.bincount(y[sensitivity], minlength=5).all():
        metrics["unflagged_f1"] = float(
            f1_score(y[sensitivity], p[sensitivity].argmax(1), average="macro")
        )
    return metrics


def comparisons(methods, draws):
    rows = []
    for a, b in PAIRS:
        lohi = paired_intervals(draws[a], draws[b])
        delta = {k: methods[a]["mean"][k] - methods[b]["mean"][k] for k in lohi}
        rows.append(
            {"candidate": a, "reference": b, "delta": delta, "interval_95": lohi}
        )
    return rows


def summarize(scores, aptos):
    rows = []
    for method, val in aptos.items():
        row = {"method": method, "aptos_f1": val}
        for t in targets.TARGETS:
            for k, v in scores[t]["methods"][method]["mean"].items():
                row[f"{t}_{k}"] = v
        rows.append(row)
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate():
    torch.set_num_threads(1)
    frames, digest = partitions()
    study = reference(digest)
    source = multi.read_source(digest)
    previous = dg.read_source(digest)
    locks = ext.load_locks(study)
    aptos = internal(study, locks, source, previous)
    data = {t: targets.load(t) for t in targets.TARGETS}
    inputs = {e: torch.cat([v[1][e] for v in data.values()]) for e in dg.ENCODERS}
    boundaries = np.cumsum([len(v[2]) for v in data.values()])[:-1]
    indices = {t: stratified_indices(v[2]) for t, v in data.items()}
    focus = {name for pair in PAIRS for name in pair}
    scores = {t: {"audit": v[0], "methods": {}} for t, v in data.items()}
    draws = {t: {} for t in data}
    for name, seed, cuts, combined in replay(
        frames, digest, inputs, locks, source, previous
    ):
        for t, p in zip(data, np.split(combined, boundaries), strict=True):
            _, _, y, width, mask = data[t]
            row = scores[t]["methods"].setdefault(name, {"runs": [], "metrics": []})
            values = score(y, width, mask, p, cuts)
            row["metrics"].append(values)
            row["runs"].append(
                {"seed": seed, **values, "confusion": ext.grade_matrix(y, p)}
            )
            if name in focus:
                draws[t].setdefault(name, []).append(
                    ext.bootstrap(y, p, cuts, indices[t])
                )
            if seed == SEEDS[-1]:
                row["mean"] = average(row.pop("metrics"))
    for t in data:
        methods = scores[t]["methods"]
        if set(methods) != set(aptos) or any(
            [r["seed"] for r in v["runs"]] != list(SEEDS) for v in methods.values()
        ):
            raise ValueError("Incomplete target comparison")
        scores[t]["contrasts"] = comparisons(
            methods, {k: average(v) for k, v in draws[t].items()}
        )
        print(
            t, len(methods), scores[t]["contrasts"][0]["delta"]["macro_f1"], flush=True
        )
    save_result(
        "comparison.json",
        {
            "seeds": SEEDS,
            "split_sha256": digest,
            "primary": PRIMARY,
            "draws": DRAWS,
            "targets": scores,
        },
        directory=OUTPUT,
    )
    summarize(scores, aptos)


if __name__ == "__main__":
    evaluate()
