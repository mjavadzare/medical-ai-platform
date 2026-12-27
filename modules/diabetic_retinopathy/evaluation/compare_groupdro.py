"""Evaluate exact-grade recall in ten groups for all Grouped v2 studies."""

import json

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation.compare_grl import PRIOR, study_data
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    bootstrap,
    evaluate,
    load_head,
    means,
    paired_intervals,
)
from modules.diabetic_retinopathy.training.group_risk import GROUPS, group_ids
from modules.diabetic_retinopathy.training.mitigation import (
    ARMS,
    SEEDS,
    clean_metrics,
    predict,
)
from modules.diabetic_retinopathy.training.train_grl import (
    ALTERNATING,
    CONDITIONAL,
    CONDITIONAL_DIR,
    EXPERIMENTS,
    load_grl,
    save_result,
)
from modules.diabetic_retinopathy.training.train_groupdro import (
    METHODS,
    OUTPUT,
    load_dro,
    spec,
)

OLD = (*ARMS, *EXPERIMENTS, *ALTERNATING, *CONDITIONAL)


class GroupEvaluation:
    """Hold the same stratified draws fixed for every head."""

    def __init__(self, groups, draws=DRAWS):
        self.cells = [np.flatnonzero(groups == g) for g in range(len(GROUPS))]
        self.counts = [len(ix) for ix in self.cells]
        if not min(self.counts) or sum(self.counts) != len(groups):
            raise ValueError("Need all ten validation groups")
        rng = np.random.default_rng(10)
        self.draws = [rng.choice(ix, (draws, len(ix))) for ix in self.cells]
        self.indices = np.hstack(self.draws)

    def score(self, y, p):
        correct = p.argmax(1) == y
        ce = -np.log(p[np.arange(len(y)), y].clip(min=np.finfo(float).tiny))
        recalls = [float(correct[ix].mean()) for ix in self.cells]
        risks = [float(ce[ix].mean()) for ix in self.cells]
        scores = {
            "recall": recalls,
            "ce": risks,
            "worst_recall": min(recalls),
            "mean_recall": float(np.mean(recalls)),
            "worst_ce": max(risks),
        }
        # The limiting cell can change between seeds and bootstrap samples.
        sampled = np.stack([correct[ix].mean(1) for ix in self.draws])
        draws = {
            "worst_recall": sampled.min(0),
            "mean_recall": sampled.mean(0),
            "worst_ce": np.stack([ce[ix].mean(1) for ix in self.draws]).max(0),
        }
        return scores, draws


def improves(arm, ref):
    return arm["worst_recall"] > ref["worst_recall"] and all(
        arm[k] >= ref[k] - 0.01 for k in ("macro_f1", "auroc")
    )


def assess(name, methods):
    recipe, eta = METHODS[name]
    adaptive = eta > 0
    fixed = name.rsplit("_", 1)[0] + "_fixed"
    row = methods[name]["mean"]
    prior = methods[PRIOR]["mean"]
    refs = {"recipe": recipe, "prior": PRIOR}
    if adaptive:
        refs["fixed"] = fixed
    gain = adaptive and improves(row, methods[fixed]["mean"])
    passes = (
        gain
        and improves(row, prior)
        and all(row[k] <= prior[k] for k in ("gray_96", "scale"))
    )
    return {"references": refs, "adaptive_gain": gain, "replacement": passes}


def choose(methods):
    passed = [name for name in METHODS if methods[name]["replacement"]]

    def rank(name):
        row = methods[name]["mean"]
        return -row["worst_recall"], row["primary"]

    return min(passed, key=rank, default=PRIOR)


def replay(name, train_key, views, y, group_eval, previous):
    is_new = name in METHODS
    loader = load_dro if is_new else (load_head if name in ARMS else load_grl)
    if is_new:
        report = json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))
        if (
            report["config"] != spec(name)
            or report["train_key"] != train_key
            or report["arm"] != name
        ):
            raise ValueError("Unexpected GroupDRO training report")
    rows, draws, clean = [], [], []
    eligible = views["original"]["eligible"].numpy()
    for i, seed in enumerate(SEEDS):
        head = loader(name, seed, train_key)
        probs = {k: predict(head, v["x"]) for k, v in views.items()}
        base = probs["original"]
        metrics = clean_metrics(y, base, views["original"]["width"])
        if is_new:
            run = report["runs"][i]
            if run["seed"] != seed or run["validation"] != metrics:
                raise ValueError(f"Checkpoint mismatch for {name}/{seed}")
        clean.append(
            {k: metrics[k] for k in ("macro_f1", "auroc", "qwk", "ece", "brier")}
        )
        groups, group_draws = group_eval.score(y, base)
        row = {"seed": seed, **evaluate(y, probs, eligible), **groups}
        rows.append(row)
        draws.append(
            {**bootstrap(y, probs, eligible, group_eval.indices), **group_draws}
        )
    result = means({k: float(v) for k, v in average(clean).items()}, rows)
    if not is_new and any(
        v != previous["methods"][name]["mean"][k] for k, v in result.items()
    ):
        raise ValueError(f"Earlier results changed for {name}")
    for k in ("worst_recall", "mean_recall", "worst_ce"):
        result[k] = float(np.mean([r[k] for r in rows]))
    summary = {
        "mean": result,
        "cell_recall": np.mean([r["recall"] for r in rows], axis=0).tolist(),
        "cell_ce": np.mean([r["ce"] for r in rows], axis=0).tolist(),
    }
    if not is_new:
        rows = [
            {
                k: r[k]
                for k in (
                    "seed",
                    "recall",
                    "ce",
                    "worst_recall",
                    "mean_recall",
                    "worst_ce",
                )
            }
            for r in rows
        ]
    return {**summary, "runs": rows}, average(draws)


def compare():
    torch.set_num_threads(1)
    train, views, y, digest = study_data()
    previous = json.loads(
        (CONDITIONAL_DIR / "comparison.json").read_text(encoding="utf-8")
    )
    if (
        previous["split_sha256"] != digest
        or previous["seeds"] != list(SEEDS)
        or previous["selection"] != PRIOR
        or set(previous["methods"]) != set(OLD)
    ):
        raise ValueError("Mismatched prior study")
    group_eval = GroupEvaluation(
        group_ids(torch.tensor(y, dtype=torch.long), views["original"]["width"]).numpy()
    )
    methods, samples = {}, {}
    for name in (*OLD, *METHODS):
        methods[name], samples[name] = replay(
            name, train["key"], views, y, group_eval, previous
        )
        stat = methods[name]["mean"]
        print(
            name,
            {k: round(stat[k], 5) for k in ("worst_recall", "macro_f1", "primary")},
            flush=True,
        )
    for name in METHODS:
        row = methods[name]
        row.update(assess(name, methods))
        row["paired_delta_95"] = {
            label: paired_intervals(samples[name], samples[ref])
            for label, ref in row["references"].items()
        }
    selected = choose(methods)
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "eligible": int(views["original"]["eligible"].sum()),
            "seeds": SEEDS,
            "groups": GROUPS,
            "counts": group_eval.counts,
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
