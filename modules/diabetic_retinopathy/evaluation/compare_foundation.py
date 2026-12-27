"""Compare frozen readouts with recipe-matched controls and the prior reference."""

import json

import torch
from sklearn.metrics import balanced_accuracy_score

from modules.diabetic_retinopathy.evaluation import compare_ordinal as prior
from modules.diabetic_retinopathy.evaluation.compare_grl import probe, study_data
from modules.diabetic_retinopathy.evaluation.compare_groupdro import GroupEvaluation
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    paired_intervals,
)
from modules.diabetic_retinopathy.evaluation.severity import fold_ids
from modules.diabetic_retinopathy.training.group_risk import group_ids
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict, width_bins
from modules.diabetic_retinopathy.training.train_foundation import (
    CONTROLS,
    OUTPUT,
    READOUTS,
    SCALED,
    arms,
    load_inputs,
    partitions,
    read_report,
    restore,
    spec,
    transform,
)
from modules.diabetic_retinopathy.training.train_grl import save_result

REFERENCE = "consistent"
SCALE_REF = f"resnet50_{SCALED}"


def qualifies(m, ref):
    return bool(
        m["macro_f1"] > ref["macro_f1"]
        and m["mae"] <= ref["mae"]
        and m["ap3"] >= ref["ap3"]
        and m["primary"] <= ref["primary"]
        and m["drift3"] <= ref["drift3"]
        and m["auroc"] >= ref["auroc"] - 0.01
        and m["worst_recall"] >= ref["worst_recall"]
    )


def summarize(readout, arm, report, key, views, original, y, groups, folds):
    if report["spec"] != spec(readout, arm, key) or [
        r["seed"] for r in report["runs"]
    ] != list(SEEDS):
        raise ValueError("Unexpected training report")

    def predictions(seed):
        head, stats = restore(readout, arm, seed, key, views["train"]["original"])
        return {k: predict(head, x) for k, x in transform(views["val"], stats).items()}

    return prior.score_heads(predictions, original, y, groups, folds, report, True)


def prior_results(train, views, y, groups, folds, digest):
    previous = json.loads(
        (prior.OUTPUT / "comparison.json").read_text(encoding="utf-8")
    )
    if (
        previous["split_sha256"] != digest
        or previous["selection"] != REFERENCE
        or previous["partition"] != "val/primary"
        or previous["seeds"] != list(SEEDS)
        or previous["counts"] != groups.counts
        or set(previous["methods"]) != {*prior.EARLIER, *prior.METHODS}
    ):
        raise ValueError("Unexpected ordinal study")
    methods, draws = {}, {}
    for name, stored in previous["methods"].items():
        row, samples = prior.replay(
            name,
            train["key"],
            views,
            y,
            groups,
            folds,
            previous,
            with_draws=name in CONTROLS,
        )
        if row["mean"] != stored["mean"] or row["runs"] != stored["runs"]:
            raise ValueError(f"Changed earlier metrics for {name}")
        methods[name] = {"mean": row["mean"]}
        if samples is not None:
            draws[name] = samples
    return methods, draws


def compare():
    torch.set_num_threads(1)
    frames, digest = partitions()
    train, views, y, study_digest = study_data()
    if digest != study_digest:
        raise ValueError("Split changed")
    original = views["original"]
    groups = GroupEvaluation(
        group_ids(torch.tensor(y, dtype=torch.long), original["width"]).numpy()
    )
    folds = fold_ids(y)
    methods, draws = prior_results(train, views, y, groups, folds, digest)
    print("Replayed all", len(methods), "previous methods", flush=True)
    diagnostics = {}
    candidates = []
    for readout in READOUTS:
        key, width, features = load_inputs(readout, frames, digest)
        report = read_report(readout)
        source = features["train"]["original"]
        if (
            report["n_train"] != len(source)
            or report["n_val"] != len(y)
            or report["features"] != source.size(1)
            or set(report["arms"]) != set(arms(readout))
        ):
            raise ValueError("Unexpected report dimensions or arms")
        predicted = probe(
            source, width_bins(width).numpy(), features["val"]["original"]
        )
        diagnostics[readout] = {
            "width_probe_balanced_accuracy": float(
                balanced_accuracy_score(
                    width_bins(original["width"]).numpy(), predicted
                )
            ),
            "features": source.size(1),
            "centered_train_rms": float(
                (source - source.mean(0)).square().sum(1).mean().sqrt()
            ),
        }
        for arm in arms(readout):
            name = f"{readout}_{arm}"
            row, samples = summarize(
                readout,
                arm,
                report["arms"][arm],
                key,
                features,
                original,
                y,
                groups,
                folds,
            )
            m = row["mean"]
            if name == SCALE_REF:
                draws[name] = samples
                refs = [REFERENCE]
            elif arm == SCALED:
                refs = [SCALE_REF, f"{readout}_consistent"]
            else:
                refs = list(dict.fromkeys([arm, REFERENCE]))
                if arm == REFERENCE:
                    draws[name] = samples
                row["qualifies"] = qualifies(m, methods[REFERENCE]["mean"])
                if row["qualifies"]:
                    candidates.append(name)
            row.update(
                readout=readout,
                recipe=arm,
                paired_delta_95={
                    ref: paired_intervals(samples, draws[ref]) for ref in refs
                },
            )
            methods[name] = row
            print(name, round(m["macro_f1"], 4), round(m["ap3"], 4), flush=True)
    selected = max(
        candidates,
        key=lambda n: (methods[n]["mean"]["macro_f1"], methods[n]["mean"]["ap3"]),
        default=REFERENCE,
    )
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n_train": len(frames["train"]),
            "n": len(y),
            "n_ge3": int((y >= 3).sum()),
            "eligible": int(original["eligible"].sum()),
            "seeds": SEEDS,
            "counts": groups.counts,
            "bootstrap_draws": DRAWS,
            "prior": REFERENCE,
            "selection": selected,
            "diagnostics": diagnostics,
            "methods": methods,
        },
        directory=OUTPUT,
    )
    print("Research reference", selected)


if __name__ == "__main__":
    compare()
