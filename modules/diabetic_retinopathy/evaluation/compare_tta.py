"""Compare predict-before-update streams with their verified static controls."""

import csv

import numpy as np
import torch
from sklearn.metrics import f1_score

from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    stratified_indices,
)
from modules.diabetic_retinopathy.evaluation.external_controls import (
    classification,
    decisions,
)
from modules.diabetic_retinopathy.evaluation.external_validation import grade_matrix
from modules.diabetic_retinopathy.evaluation.tta_controls import (
    MODELS,
    OUTPUT,
    PRIMARY,
    verified,
)
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import save_result


def shuffled_draws(y, draws=DRAWS):
    # The existing stratified sampler concatenates grades. Scramble every row.
    idx = stratified_indices(y, draws)
    return np.random.default_rng(10).permuted(idx, axis=1)


def batch_f1(y, labels):
    scores = np.zeros(len(y))
    for k in range(5):
        actual, guess = y == k, labels == k
        scores += 2 * (actual & guess).sum(1) / (actual.sum(1) + guess.sum(1)) / 5
    return scores


@torch.no_grad()
def replay_delta(y, idx, logits, source_mean):
    raw = logits[idx]
    aligned = online.mean_logits(raw, source_mean)
    return batch_f1(y[idx], aligned.argmax(-1).numpy()) - batch_f1(
        y[idx], raw.argmax(-1).numpy()
    )


def interval(y, x, stats, heads):
    idx = shuffled_draws(y)
    samples = [
        replay_delta(y, idx, head(x).double(), head(stats[0]).double())
        for head, _ in heads
    ]
    return np.quantile(np.mean(samples, axis=0), [0.025, 0.975]).tolist()


def run_arm(y, width, mask, heads, x, stats, method):
    runs = []
    matrices = []
    raw = []
    for seed, (head, cuts) in zip(SEEDS, heads, strict=True):
        stored = online.stream(head, x, stats, method, None)
        raw.append(f1_score(y, stored.argmax(1), average="macro"))
        for order in online.ORDERS:
            p = online.stream(head, x, stats, method, order)
            screened = online.stream(head, x[mask], stats, method, order)
            metrics = {
                **classification(y, p, width),
                **decisions(y, p, cuts),
                "unflagged_f1": float(
                    f1_score(y[mask], screened.argmax(1), average="macro")
                ),
                "dominant_share": float(np.bincount(p.argmax(1)).max() / len(y)),
            }
            matrices.append(grade_matrix(y, p))
            runs.append({"seed": seed, "order": order, "scores": metrics})
    by_order = [
        float(np.mean([r["scores"]["macro_f1"] for r in runs if r["order"] == s]))
        for s in online.ORDERS
    ]
    return {
        "runs": runs,
        "mean": average([r["scores"] for r in runs]),
        "mean_confusion": np.mean(matrices, axis=0).tolist(),
        "order_f1": by_order,
        "stored_order_f1": float(np.mean(raw)),
    }


def compare(data, restored):
    info, _, y, width, mask = data
    methods = {}
    target = info["target"]
    for name in MODELS:
        stats, inputs, heads = restored[name]
        x = inputs[target]
        arms = {m: run_arm(y, width, mask, heads, x, stats, m) for m in online.METHODS}
        methods[name] = arms
        print(
            target,
            name,
            [round(a["mean"]["macro_f1"], 4) for a in arms.values()],
            flush=True,
        )
    stats, inputs, heads = restored[PRIMARY]
    primary = methods[PRIMARY]
    return {
        "audit": info,
        "methods": methods,
        "mean_minus_static": {
            "delta": primary["mean"]["mean"]["macro_f1"]
            - primary["static"]["mean"]["macro_f1"],
            "interval_95": interval(y, inputs[target], stats, heads),
        },
    }


def records(prior, results):
    for name in prior["targets"]["messidor2"]["methods"]:
        methods = online.METHODS if name in MODELS else ("static",)
        for method in methods:
            row = {"model": name, "adaptation": method}
            for t, entry in results.items():
                previous = prior["targets"][t]["methods"][name]
                baseline = previous["mean"]
                if name in MODELS:
                    arm = entry["methods"][name][method]
                    values = arm["mean"]
                    lo, hi = min(arm["order_f1"]), max(arm["order_f1"])
                    stored = arm["stored_order_f1"]
                    if method == "static":
                        for k, v in baseline.items():
                            np.testing.assert_allclose(v, values[k], atol=1e-10, rtol=0)
                else:
                    matrices = np.asarray([r["confusion"] for r in previous["runs"]])
                    dominant = (matrices.sum(1).max(1) / matrices.sum((1, 2))).mean()
                    values = {**baseline, "dominant_share": dominant}
                    lo = hi = stored = baseline["macro_f1"]
                row.update({f"{t}_{k}": v for k, v in values.items()})
                row.update(
                    {
                        f"{t}_delta_f1": values["macro_f1"] - baseline["macro_f1"]
                        if method != "static"
                        else 0.0,
                        f"{t}_min_order_f1": lo,
                        f"{t}_max_order_f1": hi,
                        f"{t}_stored_order_f1": stored,
                    }
                )
            yield row


def evaluate():
    prior, data, restored = verified()
    results = {t: compare(d, restored) for t, d in data.items()}
    rows = list(records(prior, results))
    save_result(
        "comparison.json",
        {
            "primary": PRIMARY,
            "seeds": SEEDS,
            "orders": online.ORDERS,
            "batch": online.BATCH,
            "prior": online.PRIOR,
            "step": online.STEP,
            "decay": online.DECAY,
            "draws": DRAWS,
            "split_sha256": prior["split_sha256"],
            "targets": results,
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    evaluate()
