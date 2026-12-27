"""Fit linear GroupDRO heads with full training-group updates at epoch boundaries."""

import argparse
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F

from modules.diabetic_retinopathy.training.frame_features import (
    WORK,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.group_risk import (
    BOUNDARY,
    GROUPS,
    GroupRisk,
    group_ids,
)
from modules.diabetic_retinopathy.training.mitigation import (
    CONFIG,
    REPORT,
    SEEDS,
    clean_metrics,
    consistency,
    partner,
    predict,
)

OUTPUT = REPORT / "groupdro"
METHODS = {
    f"dro_{name}_{suffix}": (recipe, eta)
    for name, recipe in (("plain", "baseline"), ("paired", "consistent"))
    for suffix, eta in (("fixed", 0.0), ("05", 0.05), ("20", 0.2))
}


def spec(arm):
    recipe, eta = METHODS[arm]
    return {
        **CONFIG,
        "recipe": recipe,
        "eta": eta,
        "boundary": BOUNDARY,
        "groups": list(GROUPS),
    }


def source_losses(logits, y):
    return F.cross_entropy(logits, y.repeat(2), reduction="none").view(2, -1).mean(0)


def fit(views, y, width, arm, seed, *, epochs=CONFIG["epochs"]):
    recipe, eta = METHODS[arm]
    risk = GroupRisk(group_ids(y, width), eta)
    torch.manual_seed(seed)
    original = views["original"]
    head = torch.nn.Linear(original.size(1), 5)
    opt = torch.optim.AdamW(
        head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    trace = []
    for epoch in range(epochs):
        other = views[partner(recipe, epoch)]
        weights = risk.weights()
        for idx in torch.randperm(len(y), generator=order).split(CONFIG["batch"]):
            logits = head(torch.cat((original[idx], other[idx])))
            loss = (source_losses(logits, y[idx]) * weights[idx]).mean()
            if recipe == "consistent":
                loss = loss + CONFIG["consistency"] * consistency(*logits.chunk(2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            used = risk.mass
            losses = source_losses(torch.cat((head(original), head(other))), y)
            risks = risk.update(losses)
            trace.append([seed, epoch + 1, *used.tolist(), *risks.tolist()])
    return head.eval(), trace


def load_dro(arm, seed, key):
    checkpoint = torch.load(
        WORK / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True
    )
    if (
        checkpoint["train_key"] != key
        or checkpoint["config"] != spec(arm)
        or checkpoint["arm"] != arm
        or checkpoint["seed"] != seed
    ):
        raise ValueError("Unexpected GroupDRO checkpoint")
    head = torch.nn.Linear(2048, 5)
    head.load_state_dict(checkpoint["head"])
    return head.eval()


def train(arms):
    torch.set_num_threads(1)
    frames, digest = partitions()
    rows = frames["train"]
    val = frames["val"]
    source = load_view(rows, "train", "original", digest)
    validation = load_view(val, "val", "original", digest)
    y = torch.tensor(rows.diagnosis.to_numpy(), dtype=torch.long)
    widths = source["width"]
    views = {"original": source["x"]}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for arm in arms:
        recipe, _ = METHODS[arm]
        for epoch in (0, 1):
            name = partner(recipe, epoch)
            if name not in views:
                data = load_view(rows, "train", name, digest)
                if not torch.equal(widths, data["width"]):
                    raise ValueError("Unexpected source widths")
                views[name] = data["x"]
        runs, history = [], []
        for seed in SEEDS:
            head, trace = fit(views, y, widths, arm, seed)
            history.extend(trace)
            torch.save(
                {
                    "train_key": source["key"],
                    "config": spec(arm),
                    "arm": arm,
                    "seed": seed,
                    "head": head.state_dict(),
                },
                WORK / f"{arm}_{seed}.pt",
            )
            restored = load_dro(arm, seed, source["key"])
            p = predict(restored, validation["x"])
            np.testing.assert_array_equal(p, predict(head, validation["x"]))
            metrics = clean_metrics(val.diagnosis.to_numpy(), p, validation["width"])
            runs.append({"seed": seed, "validation": metrics})
            print(arm, seed, round(metrics["macro_f1"], 4), flush=True)
        means = {
            k: float(np.mean([r["validation"][k] for r in runs]))
            for k in ("macro_f1", "auroc", "qwk", "ece", "brier")
        }
        with (OUTPUT / f"{arm}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "seed",
                    "epoch",
                    *[f"{kind}_{g}" for kind in ("mass", "ce") for g in GROUPS],
                ]
            )
            writer.writerows(history)
        result = {
            "arm": arm,
            "config": spec(arm),
            "train_key": source["key"],
            "torch": str(torch.__version__),
            "n_train": len(y),
            "n_val": len(val),
            "train_counts": torch.bincount(group_ids(y, widths)).tolist(),
            "mean_validation": means,
            "runs": runs,
        }
        (OUTPUT / f"{arm}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(arm, means, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", choices=tuple(METHODS), nargs="+", default=list(METHODS)
    )
    train(parser.parse_args().arms)
