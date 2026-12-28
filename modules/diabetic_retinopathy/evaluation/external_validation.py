"""External evaluation of preselected APTOS models on IDRiD. No fitting."""

import json

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import confusion_matrix

from modules.diabetic_retinopathy.evaluation import idrid
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    paired_intervals,
)
from modules.diabetic_retinopathy.evaluation.external_controls import (
    COMPARATORS,
    SELECTED,
    classification,
    cutoff,
    decisions,
    frozen_heads,
    reference,
)
from modules.diabetic_retinopathy.evaluation.frame_probe import silhouette
from modules.diabetic_retinopathy.evaluation.idrid_pairs import screen
from modules.diabetic_retinopathy.evaluation.severity import sampled_ap
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict
from modules.diabetic_retinopathy.training.train_foundation import READOUTS, transform
from modules.diabetic_retinopathy.training.train_grl import save_result


def stratified(y, parts, draws=DRAWS):
    rng = np.random.default_rng(10)
    blocks = []
    for part in np.unique(parts):
        for k in range(5):
            rows = np.flatnonzero((parts == part) & (y == k))
            if not len(rows):
                raise ValueError("Missing source/grade stratum")
            blocks.append(rng.choice(rows, (draws, len(rows))))
    return np.hstack(blocks)


def bootstrap(y, p, thresholds, idx):
    """Paired metrics, preserving each source partition's grade counts."""
    true = y[idx]
    guess = p.argmax(1)[idx]
    counts = np.bincount(y, minlength=5)
    f1 = np.zeros(len(idx))
    for grade in range(5):
        mask = guess == grade
        f1 += 2 * (mask & (true == grade)).sum(1) / (counts[grade] + mask.sum(1)) / 5
    expected = (np.square(np.arange(5)[:, None] - np.arange(5)) @ counts) / len(y)
    qwk = 1 - np.square(guess - true).sum(1) / expected[guess].sum(1)
    out = {
        "macro_f1": f1,
        "qwk": qwk,
        "mae": np.abs(guess - true).mean(1),
        "miss3": ((true >= 3) & (guess < 3)).sum(1),
        "miss3_to_lt2": ((true >= 3) & (guess < 2)).sum(1),
        "ap3": sampled_ap(y >= 3, p[:, 3:].sum(1), idx),
        "brier": np.square(p - np.eye(5)[y]).sum(1)[idx].mean(1),
        "brier3": np.square(p[:, 3:].sum(1) - (y >= 3))[idx].mean(1),
    }
    confidence = p.max(1)
    residual = (p.argmax(1) == y) - confidence
    bins = np.minimum((confidence * 10).astype(int), 9)
    out["ece"] = sum(np.abs((residual * (bins == i))[idx].mean(1)) for i in range(10))
    for k in (2, 3):
        positive = true >= k
        n = positive.sum(1)
        score = p[:, k:].sum(1)[idx]
        decision = score > thresholds[str(k)]
        ranks = rankdata(score, axis=1)
        out["auroc" if k == 2 else "auroc3"] = (
            (ranks * positive).sum(1) - n * (n + 1) / 2
        ) / (n * (len(y) - n))
        out[f"sensitivity{k}"] = (positive & decision).sum(1) / n
        out[f"specificity{k}"] = (~positive & ~decision).sum(1) / (len(y) - n)
    return out


def load_locks(study):
    data = json.loads((idrid.OUTPUT / "cutoffs.json").read_text(encoding="utf-8"))
    if (
        data["selection"] != SELECTED
        or data["partition"] != "aptos/val/primary"
        or data["split_sha256"] != study["split_sha256"]
        or data["n"] != study["n"]
        or data["comparators"] != list(COMPARATORS)
        or set(data["methods"]) != set(study["methods"])
    ):
        raise ValueError("Unexpected cutoff manifest")
    return data["methods"]


def verify_cutoffs(record, readout, seed, val_y, val_p):
    row = record["runs"][SEEDS.index(seed)]
    thresholds = row["cutoffs"]
    if (
        record["readout"] != readout
        or row["seed"] != seed
        or thresholds != {str(k): cutoff(val_y, val_p, k) for k in (2, 3)}
    ):
        raise ValueError("Cutoff or validation mismatch")
    return thresholds


def load_inputs(info):
    raw = {name: idrid.load(name, info) for name in idrid.BACKBONES}
    return {
        r: raw[name] if part is None else raw[name].chunk(2, 1)[part].contiguous()
        for r, (name, part) in READOUTS.items()
    }


def grade_matrix(y, p):
    return confusion_matrix(y, p.argmax(1), labels=range(5)).tolist()


def evaluate():
    torch.set_num_threads(1)
    frames, digest = partitions()
    study = reference(digest)
    locks = load_locks(study)
    val_y = frames["val"].diagnosis.to_numpy()
    info, images, y, parts, keep = idrid.cohort()
    if info != json.loads((idrid.OUTPUT / "audit.json").read_text(encoding="utf-8")):
        raise ValueError("Unexpected cohort audit")
    width = torch.tensor([silhouette(im, 25)[0][2] for im in images])
    features = load_inputs(info)
    subsets = {
        "clean": keep,
        "all": np.ones(len(y), bool),
        "source_train": parts == "train",
        "source_test": parts == "test",
    }
    unflagged, review = screen(images[keep])
    if review["candidate_pairs"] != info["phash_within_clean"]:
        raise ValueError("Changed candidate count")
    if not unflagged.all():
        subsets["geometric_sensitivity"] = keep.copy()
        subsets["geometric_sensitivity"][keep] = unflagged
    idx = stratified(y[keep], parts[keep])
    focus = (SELECTED, *COMPARATORS)
    methods = {}
    samples = {name: [] for name in focus}
    for name, seed, readout, head, stats, val_p in frozen_heads(frames, digest):
        thresholds = verify_cutoffs(locks[name], readout, seed, val_y, val_p)
        x = transform({"original": features[readout]}, stats)["original"]
        p = predict(head, x)
        record = methods.setdefault(
            name, {"runs": [], "parts": {k: [] for k in subsets}}
        )
        for subset, mask in subsets.items():
            yy, pp = y[mask], p[mask]
            scores = {
                **classification(yy, pp, width[mask]),
                **decisions(yy, pp, thresholds),
            }
            record["parts"][subset].append(scores)
            if subset == "clean":
                record["runs"].append(
                    {
                        "seed": seed,
                        **scores,
                        "confusion": grade_matrix(yy, pp),
                    }
                )
        if name in focus:
            samples[name].append(bootstrap(y[keep], p[keep], thresholds, idx))
        if seed == SEEDS[-1]:
            record["means"] = {
                k: average(rows) for k, rows in record.pop("parts").items()
            }
            if name in focus:
                print(name, record["means"]["clean"], flush=True)
    if set(methods) != set(locks) or any(
        [r["seed"] for r in v["runs"]] != list(SEEDS) for v in methods.values()
    ):
        raise ValueError("Incomplete external replay")
    draws = {name: average(v) for name, v in samples.items()}
    save_result(
        "comparison.json",
        {
            "source": "IDRiD",
            "cohort": info,
            "geometric_review": review,
            "aptos_split_sha256": digest,
            "seeds": SEEDS,
            "selection": SELECTED,
            "bootstrap_draws": DRAWS,
            "paired_delta_95": {
                ref: paired_intervals(draws[SELECTED], draws[ref])
                for ref in COMPARATORS
            },
            "methods": methods,
        },
        directory=idrid.OUTPUT,
    )
    print(len(methods), "external configurations complete")


if __name__ == "__main__":
    evaluate()
