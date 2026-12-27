"""Compare conditional and pooled adversaries with paired within-grade probes."""

import json

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation.compare_grl import (
    PRIOR,
    probe,
    replay,
    study_data,
)
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    paired_intervals,
    qualifies,
    stratified_indices,
)
from modules.diabetic_retinopathy.training.mitigation import ARMS, SEEDS, width_bins
from modules.diabetic_retinopathy.training.train_grl import (
    ALTERNATING,
    CONDITIONAL,
    CONDITIONAL_DIR,
    EXPERIMENTS,
    MULTISTEP,
    save_result,
)


class WithinGrade:
    """Five balanced binary width tasks. Select support and fit probes on training data."""

    def __init__(self, train_y, train_bins, val_y, val_bins, draws=DRAWS):
        self.support = []
        self.groups = []
        rng = np.random.default_rng(10)
        for grade in range(5):
            counts = np.bincount(train_bins[train_y == grade], minlength=3)
            pair = np.argsort(-counts, kind="stable")[:2]
            if not counts[pair].all():
                raise ValueError("Need at least two width bins per training grade")
            train_idx = np.flatnonzero((train_y == grade) & np.isin(train_bins, pair))
            cells = [np.flatnonzero((val_y == grade) & (val_bins == k)) for k in pair]
            if any(len(cell) == 0 for cell in cells):
                raise ValueError("Selected width bin absent in validation")
            val_idx = np.concatenate(cells)
            self.support.append(
                {
                    "grade": grade,
                    "bins": pair.tolist(),
                    "train_counts": counts.tolist(),
                    "val_counts": np.bincount(
                        val_bins[val_y == grade], minlength=3
                    ).tolist(),
                    "n_val_probe": len(val_idx),
                }
            )
            # Positions relative to val_idx. Each cell keeps its own size in every draw.
            indices = []
            for k in pair:
                pos = np.flatnonzero(val_bins[val_idx] == k)
                indices.append((pos, rng.choice(pos, (draws, len(pos)))))
            self.groups.append(
                (train_idx, train_bins[train_idx], val_idx, val_bins[val_idx], indices)
            )

    def score(self, train_x, val_x):
        scores, replicates = [], []
        for tr, labels, va, targets, indices in self.groups:
            guess = probe(train_x[tr], labels, val_x[va])
            correct = guess == targets
            scores.append(float(np.mean([correct[pos].mean() for pos, _ in indices])))
            replicates.append(
                np.mean([correct[idx].mean(1) for _, idx in indices], axis=0)
            )
        return scores, np.mean(replicates, axis=0)

    @torch.no_grad()
    def measure(self, head, train_x, val_x, projected):
        def centered(x):
            out = head(x)
            return out - out.mean(1, keepdim=True)

        features = {"within_output": (centered(train_x), centered(val_x))}
        if projected:
            features["within_hidden"] = (head.project(train_x), head.project(val_x))
        by_grade, draws = {}, {}
        for k, pair in features.items():
            by_grade[k], draws[k] = self.score(*pair)
        return {
            "by_grade": by_grade,
            **{k: float(np.mean(v)) for k, v in by_grade.items()},
        }, draws


def references(arm):
    pooled = CONDITIONAL[arm]
    base = ALTERNATING.get(pooled, (pooled, 0))[0]
    return {"pooled": pooled, "zero": base.split("_")[0] + "_control", "prior": PRIOR}


def assess(arm, methods):
    refs = references(arm)
    candidate = methods[arm]["mean"]
    flags = {}
    for label, name in refs.items():
        base = methods[name]["mean"]
        flags[label] = qualifies(candidate, base) and (
            label == "prior" or candidate["within_hidden"] < base["within_hidden"]
        )
    return {"references": refs, "passes": flags, "replacement": all(flags.values())}


def choose(methods):
    candidates = [arm for arm in CONDITIONAL if methods[arm]["replacement"]]
    return min(candidates, key=lambda k: methods[k]["mean"]["primary"], default=PRIOR)


def compare():
    torch.set_num_threads(1)
    train, views, y, digest = study_data()
    original = views["original"]
    prior = json.loads((MULTISTEP / "comparison.json").read_text(encoding="utf-8"))
    if (
        prior["split_sha256"] != digest
        or prior["selection"] != PRIOR
        or prior["seeds"] != list(SEEDS)
        or prior["partition"] != "val/primary"
    ):
        raise ValueError("Mismatched multistep study")
    within = WithinGrade(
        train["grades"],
        width_bins(train["width"]).numpy(),
        y,
        width_bins(original["width"]).numpy(),
    )
    indices = stratified_indices(y)
    methods, samples = {}, {}
    for arm in (*ARMS, *EXPERIMENTS, *ALTERNATING, *CONDITIONAL):
        result, samples[arm] = replay(
            arm, train, views, y, indices, track_gap=True, within_grade=within
        )
        stat = result["mean"]
        if arm not in CONDITIONAL:
            if any(stat[k] != v for k, v in prior["methods"][arm]["mean"].items()):
                raise ValueError(f"Prior result mismatch for {arm}")
            result.pop("runs")
        methods[arm] = result
        print(
            arm,
            {
                k: round(stat[k], 5)
                for k in ("macro_f1", "primary", "within_output", "within_hidden")
                if k in stat
            },
            flush=True,
        )
    for arm in CONDITIONAL:
        row = methods[arm]
        row.update(assess(arm, methods))
        row["paired_delta_95"] = {}
        for label, name in row["references"].items():
            # Only the conditional adversary knows the reference grade.
            common = {
                k: v
                for k, v in samples[name].items()
                if k not in ("adversary", "probe_gap")
            }
            row["paired_delta_95"][label] = paired_intervals(samples[arm], common)
    selection = choose(methods)
    save_result(
        "comparison.json",
        {
            "split_sha256": digest,
            "partition": "val/primary",
            "n": len(y),
            "eligible": int(original["eligible"].sum()),
            "seeds": SEEDS,
            "bootstrap_draws": DRAWS,
            "width_support": within.support,
            "prior": PRIOR,
            "selection": selection,
            "methods": methods,
        },
        directory=CONDITIONAL_DIR,
    )
    print("Retained for follow-up", selection)


if __name__ == "__main__":
    compare()
