"""Compare paired validation predictions and uncertainty across fixed training seeds."""

import json

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from modules.diabetic_retinopathy.evaluation.frame_sensitivity import paired_metrics
from modules.diabetic_retinopathy.training.frame_features import (
    VIEWS,
    WORK,
    identity,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.mitigation import (
    ARMS,
    CONFIG,
    REPORT,
    SEEDS,
    clean_metrics,
    predict,
    write_report,
)

DRAWS = 1000
PRIMARY = ("gray_96", "scale")


def stratified_indices(y, draws=DRAWS):
    rng = np.random.default_rng(10)
    return np.hstack(
        [
            rng.choice(idx, (draws, len(idx)))
            for idx in (np.flatnonzero(y == label) for label in range(5))
        ]
    )


def score(p):
    return p[:, 2:].sum(1)


def bootstrap(y, predictions, eligible, idx):
    """One seed. Use exactly the same resampled rows for every model and view."""
    base = predictions["original"]
    pred = base.argmax(1)[idx]
    labels = y[idx]
    f1 = np.zeros(len(idx))
    for grade in range(5):
        actual, guessed = labels == grade, pred == grade
        f1 += 2 * (actual & guessed).sum(1) / (actual.sum(1) + guessed.sum(1)) / 5
    positive = labels >= 2
    n = positive.sum(1)
    ranks = rankdata(score(base)[idx], method="average", axis=1)
    auc = ((positive * ranks).sum(1) - n * (n + 1) / 2) / (n * (labels.shape[1] - n))
    draws = {"macro_f1": f1, "auroc": auc}
    for view in PRIMARY:
        drift = np.abs(score(predictions[view]) - score(base))[idx]
        if view == "gray_96":
            drift = np.sum(drift * eligible[idx], axis=1) / eligible[idx].sum(1)
        else:
            drift = drift.mean(1)
        draws[view] = drift
    draws["primary"] = (draws["gray_96"] + draws["scale"]) / 2
    return draws


def evaluate(y, predictions, eligible):
    base = predictions["original"]
    result = {
        "outline_auroc": float(roc_auc_score(y >= 2, score(predictions["outline"])))
    }
    for view in ("gray_32", "gray_96", "scale"):
        modified = predictions[view]
        if view.startswith("gray"):
            if not np.allclose(base[~eligible], modified[~eligible], atol=1e-6, rtol=0):
                raise ValueError("Unchanged background control failed")
            mask = eligible
        else:
            mask = np.ones_like(eligible)
        row = paired_metrics(base[mask], modified[mask])
        row["mean_abs_delta_p_ge2"] = float(
            np.abs(score(base) - score(modified))[mask].mean()
        )
        result[view] = row
    return result


def average(items):
    return {key: np.mean([item[key] for item in items], axis=0) for key in items[0]}


def means(clean, runs):
    result = {
        **clean,
        "outline_auroc": float(np.mean([r["outline_auroc"] for r in runs])),
    }
    for view in ("gray_32", "gray_96", "scale"):
        summary = average([r[view] for r in runs])
        result[view] = float(summary["mean_abs_delta_p_ge2"])
        result[view + "_grade_flips"] = float(summary["grade_flips"])
        result[view + "_flag_flips"] = float(
            summary["flag_off_to_on"] + summary["flag_on_to_off"]
        )
    result["primary"] = (result["gray_96"] + result["scale"]) / 2
    return result


def qualifies(values, base):
    return all(
        values[key] >= base[key] - 0.01 for key in ("macro_f1", "auroc")
    ) and all(values[key] < base[key] for key in PRIMARY)


def paired_intervals(arm, base):
    return {
        metric: np.quantile(arm[metric] - base[metric], [0.025, 0.975]).tolist()
        for metric in base
    }


def load_head(arm, seed, train_key):
    checkpoint = torch.load(
        WORK / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if (
        checkpoint["train_key"] != train_key
        or checkpoint["config"] != CONFIG
        or checkpoint["arm"] != arm
        or checkpoint["seed"] != seed
    ):
        raise ValueError("Mismatched head or training data")
    head = torch.nn.Linear(2048, 5)
    head.load_state_dict(checkpoint["head"])
    return head.eval()


def compare():
    torch.set_num_threads(1)
    frames, digest = partitions()
    train_key = identity(frames["train"], "train", "original", digest)
    val = frames["val"]
    y = val.diagnosis.to_numpy()
    views = {view: load_view(val, "val", view, digest) for view in VIEWS["val"]}
    original = views["original"]
    for view in views.values():
        for key in ("width", "eligible"):
            if not torch.equal(view[key], original[key]):
                raise ValueError("Mismatched validation view metadata")
    eligible = original["eligible"].numpy()
    indices = stratified_indices(y)
    methods = {}
    samples = {}
    for arm in ARMS:
        report = json.loads((REPORT / f"{arm}.json").read_text(encoding="utf-8"))
        if (
            report["arm"] != arm
            or report["split_sha256"] != digest
            or report["config"] != CONFIG
        ):
            raise ValueError("Incompatible training report")
        runs, draws, clean = [], [], []
        for seed, record in zip(SEEDS, report["runs"], strict=True):
            head = load_head(arm, seed, train_key)
            predictions = {
                name: predict(head, data["x"]) for name, data in views.items()
            }
            metrics = clean_metrics(y, predictions["original"], original["width"])
            if record["seed"] != seed or metrics != record["validation"]:
                raise ValueError("Checkpoint replay differs from clean validation")
            clean.append({k: metrics[k] for k in report["mean_validation"]})
            runs.append({"seed": seed, **evaluate(y, predictions, eligible)})
            draws.append(bootstrap(y, predictions, eligible, indices))
        samples[arm] = average(draws)
        result = means({k: float(v) for k, v in average(clean).items()}, runs)
        methods[arm] = {"mean": result, "runs": runs}
        print(arm, result, flush=True)

    baseline = methods["baseline"]["mean"]
    shortlist = []
    for arm in ARMS[1:]:
        row = methods[arm]
        row["paired_delta_95"] = paired_intervals(samples[arm], samples["baseline"])
        row["qualifies"] = qualifies(row["mean"], baseline)
        if row["qualifies"]:
            shortlist.append(arm)
    shortlist.sort(key=lambda name: methods[name]["mean"]["primary"])
    selection = shortlist[0] if shortlist else "baseline"
    print("Validation selection", selection)
    write_report(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "eligible": int(eligible.sum()),
            "bootstrap_draws": DRAWS,
            "seeds": SEEDS,
            "shortlist": shortlist,
            "selection": selection,
            "methods": methods,
        },
    )


if __name__ == "__main__":
    compare()
