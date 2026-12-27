"""Replay all heads and probe field-width information on Grouped v2 validation."""

import json

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    bootstrap,
    evaluate,
    load_head,
    means,
    paired_intervals,
    qualifies,
    stratified_indices,
)
from modules.diabetic_retinopathy.models.gradient_reversal import route_width
from modules.diabetic_retinopathy.training.frame_features import (
    VIEWS,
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
    width_bins,
)
from modules.diabetic_retinopathy.training.train_grl import (
    CONDITIONAL,
    EXPERIMENTS,
    load_grl,
    report_directory,
    save_result,
    setting,
)

PRIOR = "consistent"


def balanced_accuracy(target, guess, indices):
    """Macro recall on each supplied draw, keeping its own bin denominators."""
    labels = target[indices]
    correct = (target == guess)[indices]
    scores = np.zeros(len(indices))
    for k in range(3):
        mask = labels == k
        counts = mask.sum(1)
        if not counts.all():
            raise ValueError("Missing width bin in evaluation draw")
        scores += (mask & correct).sum(1) / counts / 3
    return scores


def probe(train_x, train_bins, val_x):
    estimator = make_pipeline(
        StandardScaler(), RidgeClassifier(alpha=1.0, class_weight="balanced")
    )
    estimator.fit(train_x.double().numpy(), train_bins)
    return estimator.predict(val_x.double().numpy())


@torch.no_grad()
def width_predictions(head, train, val, projected, *, auxiliary_grades=None):
    train_bins = width_bins(train["width"]).numpy()

    def centered(data):
        logits = head(data["x"])
        return logits - logits.mean(1, keepdim=True)

    result = {"output_probe": probe(centered(train), train_bins, centered(val))}
    if projected:
        hidden = head.project(val["x"])
        result["hidden_probe"] = probe(head.project(train["x"]), train_bins, hidden)
        result["adversary"] = (
            route_width(head.width(hidden), auxiliary_grades).argmax(1).numpy()
        )
    return result


def replay(arm, train, views, y, indices, *, track_gap=False, within_grade=None):
    projected = arm not in ARMS
    key = train["key"]
    directory = report_directory(arm) if projected else REPORT
    path = directory / f"{arm}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    config = setting(arm)[2] if projected else CONFIG
    matching = (
        report["train_key"] == key
        if projected
        else (
            report["split_sha256"] == key["split_sha256"]
            and report["weights_sha256"] == key["weights"]
        )
    )
    if not matching or report["arm"] != arm or report["config"] != config:
        raise ValueError("Incompatible training report")
    original = views["original"]
    bins = width_bins(original["width"]).numpy()
    eligible = original["eligible"].numpy()
    runs, draws, clean = [], [], []
    for seed, record in zip(SEEDS, report["runs"], strict=True):
        head = (load_grl if projected else load_head)(arm, seed, key)
        probs = {name: predict(head, data["x"]) for name, data in views.items()}
        metrics = clean_metrics(y, probs["original"], original["width"])
        if seed != record["seed"] or metrics != record["validation"]:
            raise ValueError(f"Clean validation mismatch for {arm}/{seed}")
        clean.append({k: metrics[k] for k in report["mean_validation"]})
        row = {"seed": seed, **evaluate(y, probs, eligible)}
        sample = bootstrap(y, probs, eligible, indices)
        probes = width_predictions(
            head,
            train,
            original,
            projected,
            auxiliary_grades=torch.tensor(y, dtype=torch.long)
            if arm in CONDITIONAL
            else None,
        )
        for name, guess in probes.items():
            row[name] = float(
                balanced_accuracy(bins, guess, np.arange(len(y))[None, :])[0]
            )
            sample[name] = balanced_accuracy(bins, guess, indices)
        if track_gap and projected:
            row["probe_gap"] = abs(row["hidden_probe"] - row["adversary"])
            sample["probe_gap"] = np.abs(sample["hidden_probe"] - sample["adversary"])
        if within_grade is not None:
            scores, interval_draws = within_grade.measure(
                head, train["x"], original["x"], projected
            )
            row.update(scores)
            sample.update(interval_draws)
        runs.append(row)
        draws.append(sample)
    result = means({k: float(v) for k, v in average(clean).items()}, runs)
    probe_metrics = list(probes)
    if track_gap and projected:
        probe_metrics.append("probe_gap")
    if within_grade is not None:
        probe_metrics.extend(interval_draws)
    for name in probe_metrics:
        result[name] = float(np.mean([r[name] for r in runs]))
    report = {"mean": result, "runs": runs}
    if within_grade is not None:
        report["by_grade"] = {
            k: np.mean([r["by_grade"][k] for r in runs], axis=0).tolist()
            for k in interval_draws
        }
    return report, average(draws)


def screen(candidate, control, prior):
    vs_control = (
        qualifies(candidate, control)
        and candidate["hidden_probe"] < control["hidden_probe"]
    )
    return {
        "beats_control": vs_control,
        "replacement": vs_control and qualifies(candidate, prior),
    }


def study_data():
    frames, digest = partitions()
    train = load_view(frames["train"], "train", "original", digest)
    train["grades"] = frames["train"].diagnosis.to_numpy()
    y = frames["val"].diagnosis.to_numpy()
    views = {
        name: load_view(frames["val"], "val", name, digest) for name in VIEWS["val"]
    }
    original = views["original"]
    for view in views.values():
        for key in ("width", "eligible"):
            if not torch.equal(view[key], original[key]):
                raise ValueError("Mismatched validation metadata")
    return train, views, y, digest


def compare():
    torch.set_num_threads(1)
    train, views, y, digest = study_data()
    original = views["original"]
    prior = json.loads((REPORT / "comparison.json").read_text(encoding="utf-8"))
    if prior["split_sha256"] != digest or prior["selection"] != PRIOR:
        raise ValueError("Unexpected reference study")
    indices = stratified_indices(y)
    methods, samples = {}, {}
    for arm in (*ARMS, *EXPERIMENTS):
        methods[arm], samples[arm] = replay(arm, train, views, y, indices)
        stat = methods[arm]["mean"]
        if arm in ARMS and any(
            stat[k] != v for k, v in prior["methods"][arm]["mean"].items()
        ):
            raise ValueError("Reference sensitivity mismatch")
        print(
            arm,
            {
                k: round(stat[k], 4)
                for k in ("macro_f1", "primary", "output_probe", "hidden_probe")
                if k in stat
            },
            flush=True,
        )
    candidates = []
    for arm, (_, strength) in EXPERIMENTS.items():
        row = methods[arm]
        row["delta_vs_prior_95"] = paired_intervals(samples[arm], samples[PRIOR])
        if strength:
            control = arm.split("_")[0] + "_control"
            row["control"] = control
            row["delta_vs_control_95"] = paired_intervals(
                samples[arm], samples[control]
            )
            row.update(
                screen(row["mean"], methods[control]["mean"], methods[PRIOR]["mean"])
            )
            if row["replacement"]:
                candidates.append(arm)
    winner = min(
        candidates, key=lambda name: methods[name]["mean"]["primary"], default=PRIOR
    )
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "eligible": int(original["eligible"].sum()),
            "seeds": SEEDS,
            "bootstrap_draws": DRAWS,
            "prior": PRIOR,
            "selection": winner,
            "methods": methods,
        },
    )
    print("Retained for follow-up", winner)


if __name__ == "__main__":
    compare()
