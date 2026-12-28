"""Replay frozen checkpoints and fix cutoffs on APTOS validation alone."""

import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from modules.diabetic_retinopathy.evaluation import compare_ordinal as prior
from modules.diabetic_retinopathy.evaluation.idrid import OUTPUT
from modules.diabetic_retinopathy.training import train_foundation as foundation
from modules.diabetic_retinopathy.training.frame_features import load_view, partitions
from modules.diabetic_retinopathy.training.mitigation import (
    SEEDS,
    clean_metrics,
    predict,
)
from modules.diabetic_retinopathy.training.train_grl import save_result

SELECTED = "dinov3_cls_ord_paired_cost"
COMPARATORS = (
    "consistent",
    "ord_paired_cost",
    "dinov3_cls_consistent",
    "dinov2_patch_width",
)
PREVIOUS = (*prior.EARLIER, *prior.METHODS)


def cutoff(y, p, k):
    scores = p[y < k, k:].sum(1)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid validation negatives")
    # Strict > excludes the first disallowed negative and all its ties.
    return float(np.sort(scores)[::-1][len(scores) // 20])


def classification(y, p, width):
    if (
        p.shape != (len(y), 5)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Invalid grade probabilities")
    clean = clean_metrics(y, p, width)
    positive = y >= 3
    score = p[:, 3:].sum(1)
    pred = p.argmax(1)
    return {
        **{k: clean[k] for k in ("macro_f1", "qwk", "auroc", "ece", "brier")},
        "mae": float(np.abs(y - pred).mean()),
        "ap3": float(average_precision_score(positive, score)),
        "auroc3": float(roc_auc_score(positive, score)),
        "brier3": float(np.square(score - positive).mean()),
        "miss3": int((pred[positive] < 3).sum()),
        "miss3_to_lt2": int((pred[positive] < 2).sum()),
    }


def decisions(y, p, thresholds):
    result = {}
    for k in (2, 3):
        actual = y >= k
        decision = p[:, k:].sum(1) > thresholds[str(k)]
        result[f"sensitivity{k}"] = float(decision[actual].mean())
        result[f"specificity{k}"] = float((~decision[~actual]).mean())
    return result


def frozen_heads(frames, digest):
    """Yield each model with its APTOS scores and training-only transform."""
    for readout in foundation.READOUTS:
        key, _, views = foundation.load_inputs(readout, frames, digest)
        train = views["train"]["original"]
        val = views["val"]["original"]
        if readout == "resnet50":
            for name in PREVIOUS:
                for seed in SEEDS:
                    head = prior.load_model(name, seed, key)
                    yield name, seed, readout, head, None, predict(head, val)
        for arm in foundation.arms(readout):
            for seed in SEEDS:
                head, stats = foundation.restore(readout, arm, seed, key, train)
                x = foundation.transform({"original": val}, stats)["original"]
                yield f"{readout}_{arm}", seed, readout, head, stats, predict(head, x)


def reference(digest):
    study = json.loads(
        (foundation.OUTPUT / "comparison.json").read_text(encoding="utf-8")
    )
    if (
        study["partition"] != "val/primary"
        or study["split_sha256"] != digest
        or study["selection"] != SELECTED
        or study["seeds"] != list(SEEDS)
        or len(study["methods"]) != 86
    ):
        raise ValueError("Unexpected APTOS benchmark")
    return study


def lock():
    torch.set_num_threads(1)
    frames, digest = partitions()
    study = reference(digest)
    val = frames["val"]
    width = load_view(val, "val", "original", digest)["width"]
    y = val.diagnosis.to_numpy()
    methods = {}
    for name, seed, readout, _, _, p in frozen_heads(frames, digest):
        metrics = classification(y, p, width)
        thresholds = {str(k): cutoff(y, p, k) for k in (2, 3)}
        row = {"seed": seed, "cutoffs": thresholds, **decisions(y, p, thresholds)}
        entry = methods.setdefault(
            name, {"readout": readout, "runs": [], "metrics": []}
        )
        entry["runs"].append(row)
        entry["metrics"].append(metrics)
    if set(methods) != set(study["methods"]):
        raise ValueError("Missing models")
    for name, entry in methods.items():
        if [r["seed"] for r in entry["runs"]] != list(SEEDS):
            raise ValueError("Unmatched seeds")
        rows = entry.pop("metrics")
        for k in rows[0]:
            if np.mean([r[k] for r in rows]) != study["methods"][name]["mean"][k]:
                raise ValueError(f"Changed internal result for {name}/{k}")
    save_result(
        "cutoffs.json",
        {
            "partition": "aptos/val/primary",
            "n": len(y),
            "split_sha256": digest,
            "rule": "strict >, false positives <= 5% of validation negatives",
            "selection": SELECTED,
            "comparators": COMPARATORS,
            "methods": methods,
        },
        directory=OUTPUT,
    )
    print(
        len(methods),
        "configurations verified",
        len(methods) * len(SEEDS) * 2,
        "cutoffs frozen",
    )


if __name__ == "__main__":
    lock()
