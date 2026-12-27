"""Replay all 50 methods on Grouped v2 validation and compare grade errors."""

import json

import torch

from modules.diabetic_retinopathy.evaluation.compare_grl import study_data
from modules.diabetic_retinopathy.evaluation.compare_groupdro import (
    OLD,
    GroupEvaluation,
)
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    evaluate,
    load_head,
    means,
    paired_intervals,
)
from modules.diabetic_retinopathy.evaluation.severity import (
    FOLD_SEED,
    FOLDS,
    fold_ids,
    paired_draws,
    severity_metrics,
)
from modules.diabetic_retinopathy.training.group_risk import GROUPS, group_ids
from modules.diabetic_retinopathy.training.mitigation import (
    ARMS,
    SEEDS,
    clean_metrics,
    predict,
)
from modules.diabetic_retinopathy.training.train_grl import load_grl, save_result
from modules.diabetic_retinopathy.training.train_groupdro import METHODS as DRO
from modules.diabetic_retinopathy.training.train_groupdro import OUTPUT as PREVIOUS
from modules.diabetic_retinopathy.training.train_groupdro import load_dro
from modules.diabetic_retinopathy.training.train_ordinal import (
    METHODS,
    OUTPUT,
    load_ordinal,
    spec,
)

PRIOR = "consistent"
EARLIER = (*OLD, *DRO)


def qualifies(row, control, reference):
    for other in (control, reference):
        if not (
            row["mae"] < other["mae"]
            and row["ap3"] > other["ap3"]
            and row["macro_f1"] >= other["macro_f1"] - 0.01
            and row["auroc"] >= other["auroc"] - 0.01
        ):
            return False
    return all(row[key] <= reference[key] for key in ("primary", "drift3"))


def load_model(name, seed, key):
    if name in METHODS:
        return load_ordinal(name, seed, key)
    if name in DRO:
        return load_dro(name, seed, key)
    if name in ARMS:
        return load_head(name, seed, key)
    return load_grl(name, seed, key)


def replay(name, key, views, y, groups, folds, previous, *, with_draws=None):
    report = None
    if name in METHODS:
        report = json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))
        if (
            report["config"] != spec(name)
            or report["train_key"] != key
            or report["arm"] != name
            or [r["seed"] for r in report["runs"]] != list(SEEDS)
        ):
            raise ValueError("Mismatched training report")

    def predictions(seed):
        head = load_model(name, seed, key)
        return {k: predict(head, view["x"]) for k, view in views.items()}

    if with_draws is None:
        with_draws = name in METHODS or name in ("baseline", PRIOR)
    row, draws = score_heads(
        predictions, views["original"], y, groups, folds, report, with_draws
    )
    if name in EARLIER:
        prior = previous["methods"][name]["mean"]
        for k, value in prior.items():
            if row["mean"][k] != value:
                raise ValueError(f"Prior metric changed for {name}/{k}")
    return row, draws


def score_heads(predictions, original, y, groups, folds, report, with_draws):
    """Score the same seeds and views independently of the feature source."""
    eligible = original["eligible"].numpy()
    widths = original["width"]
    clean, stress, rows, samples = [], [], [], []
    for i, seed in enumerate(SEEDS):
        probs = predictions(seed)
        p = probs["original"]
        metrics = clean_metrics(y, p, widths)
        if report is not None and metrics != report["runs"][i]["validation"]:
            raise ValueError(f"Unexpected validation predictions for seed {seed}")
        clean.append(
            {k: metrics[k] for k in ("macro_f1", "qwk", "auroc", "ece", "brier")}
        )
        stress.append(evaluate(y, probs, eligible))
        group, _ = groups.score(y, p)
        severity = severity_metrics(y, probs, eligible, folds)
        rows.append(
            {
                **severity,
                **{k: group[k] for k in ("worst_recall", "mean_recall", "worst_ce")},
            }
        )
        if with_draws:
            samples.append(paired_draws(y, probs, eligible, groups.indices))

    result = {**means(average(clean), stress), **average(rows)}
    runs = [{"seed": seed, **clean[i], **rows[i]} for i, seed in enumerate(SEEDS)]
    return {"mean": result, "runs": runs}, average(samples) if samples else None


def compare():
    torch.set_num_threads(1)
    train, views, y, digest = study_data()
    previous = json.loads((PREVIOUS / "comparison.json").read_text(encoding="utf-8"))
    groups = GroupEvaluation(
        group_ids(torch.tensor(y, dtype=torch.long), views["original"]["width"]).numpy()
    )
    if (
        previous["split_sha256"] != digest
        or previous["partition"] != "val/primary"
        or previous["seeds"] != list(SEEDS)
        or previous["counts"] != groups.counts
        or previous["selection"] != PRIOR
        or set(previous["methods"]) != set(EARLIER)
    ):
        raise ValueError("Mismatched GroupDRO study")
    folds = fold_ids(y)
    methods, samples = {}, {}
    for name in (*EARLIER, *METHODS):
        methods[name], samples[name] = replay(
            name, train["key"], views, y, groups, folds, previous
        )
        m = methods[name]["mean"]
        print(name, "MAE", round(m["mae"], 4), "AP3", round(m["ap3"], 4), flush=True)
    candidates = []
    for name, (control, objective) in METHODS.items():
        row = methods[name]
        refs = [control, PRIOR]
        if objective == "joint":
            prefix = name.removesuffix("joint")
            refs.extend([prefix + "ordinal", prefix + "severity"])
        row["control"] = control
        row["paired_delta_95"] = {
            ref: paired_intervals(samples[name], samples[ref])
            for ref in dict.fromkeys(refs)
        }
        row["qualifies"] = qualifies(
            row["mean"], methods[control]["mean"], methods[PRIOR]["mean"]
        )
        if row["qualifies"]:
            candidates.append(name)
    selected = min(
        candidates,
        key=lambda n: (methods[n]["mean"]["mae"], -methods[n]["mean"]["ap3"]),
        default=PRIOR,
    )
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "n_ge3": int((y >= 3).sum()),
            "eligible": int(views["original"]["eligible"].sum()),
            "groups": GROUPS,
            "counts": groups.counts,
            "seeds": SEEDS,
            "folds": FOLDS,
            "fold_seed": FOLD_SEED,
            "bootstrap_draws": DRAWS,
            "prior": PRIOR,
            "selection": selected,
            "methods": methods,
        },
        directory=OUTPUT,
    )
    print("Selection", selected)


if __name__ == "__main__":
    compare()
