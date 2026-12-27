"""Matched Grouped v2 training with an adversarial field-width objective."""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from modules.diabetic_retinopathy.models.gradient_reversal import AdversarialHead
from modules.diabetic_retinopathy.training.frame_features import (
    WORK,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.mitigation import (
    CONFIG,
    REPORT,
    SEEDS,
    clean_metrics,
    consistency,
    partner,
    predict,
    sample_weights,
    width_bins,
)

OUTPUT = REPORT / "grl"
SETTINGS = {**CONFIG, "hidden_dim": 64, "ramp_epochs": 10}
EXPERIMENTS = {
    f"{name}_{suffix}": (recipe, strength)
    for recipe, name in (("baseline", "plain"), ("consistent", "paired"))
    for suffix, strength in (("control", 0.0), ("grl05", 0.05), ("grl20", 0.20))
}


def save_result(filename, data):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / filename).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def domain_weights(bins):
    counts = torch.bincount(bins, minlength=3)
    if len(counts) != 3 or not counts.all():
        raise ValueError("Need all three width bins")
    return len(bins) / (3 * counts.float())


def coefficient(maximum, epoch):
    return maximum * min((epoch + 1) / SETTINGS["ramp_epochs"], 1.0)


def fit(views, y, width, arm, seed, *, epochs=SETTINGS["epochs"]):
    recipe, maximum = EXPERIMENTS[arm]
    torch.manual_seed(seed)
    head = AdversarialHead(views["original"].shape[1], SETTINGS["hidden_dim"])
    opt = torch.optim.AdamW(
        head.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    bins = width_bins(width)
    width_weight = domain_weights(bins)
    grade_weight = sample_weights(y, width, False)
    history = []
    for epoch in range(epochs):
        second = views[partner(recipe, epoch)]
        strength = coefficient(maximum, epoch)
        totals = np.zeros(2)
        for idx in torch.randperm(len(y), generator=order).split(SETTINGS["batch"]):
            x = torch.cat([views["original"][idx], second[idx]])
            grade_logits, width_logits = head.paired_logits(x, strength)
            ce = F.cross_entropy(grade_logits, y[idx].repeat(2), reduction="none")
            task = (ce.view(2, -1) * grade_weight[idx]).mean()
            if recipe == "consistent":
                task = task + SETTINGS["consistency"] * consistency(
                    *grade_logits.chunk(2)
                )
            # Weight against the whole training distribution, even for sparse minibatches.
            domain = F.cross_entropy(
                width_logits, bins[idx], weight=width_weight, reduction="sum"
            ) / len(idx)
            opt.zero_grad(set_to_none=True)
            (task + domain).backward()
            opt.step()
            totals += np.array([task.item(), domain.item()]) * len(idx)
        scheduler.step()
        history.append((totals / len(y)).round(6).tolist())
    return head.eval(), history


def metadata(arm, seed, key):
    recipe, maximum = EXPERIMENTS[arm]
    return {
        "arm": arm,
        "seed": seed,
        "recipe": recipe,
        "max_strength": maximum,
        "train_key": key,
        "config": SETTINGS,
    }


def load_grl(arm, seed, key):
    checkpoint = torch.load(
        WORK / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if checkpoint["metadata"] != metadata(arm, seed, key):
        raise ValueError("Mismatched GRL checkpoint")
    head = AdversarialHead(hidden_dim=SETTINGS["hidden_dim"])
    head.load_state_dict(checkpoint["head"])
    return head.eval()


def train(arms):
    torch.set_num_threads(1)
    frames, digest = partitions()
    train_rows, val = frames["train"], frames["val"]
    train_data = load_view(train_rows, "train", "original", digest)
    key = train_data["key"]
    width = train_data["width"]
    val_data = load_view(val, "val", "original", digest)
    views = {"original": train_data["x"]}
    y = torch.tensor(train_rows.diagnosis.to_numpy(), dtype=torch.long)
    for arm in arms:
        recipe, maximum = EXPERIMENTS[arm]
        if recipe == "consistent" and "background" not in views:
            for name in ("background", "scale"):
                data = load_view(train_rows, "train", name, digest)
                if not torch.equal(data["width"], width):
                    raise ValueError("Mismatched source widths")
                views[name] = data["x"]
        runs = []
        for seed in SEEDS:
            head, history = fit(views, y, width, arm, seed)
            torch.save(
                {"metadata": metadata(arm, seed, key), "head": head.state_dict()},
                WORK / f"{arm}_{seed}.pt",
            )
            restored = load_grl(arm, seed, key)
            probs = predict(restored, val_data["x"])
            np.testing.assert_array_equal(probs, predict(head, val_data["x"]))
            metrics = clean_metrics(val.diagnosis.to_numpy(), probs, val_data["width"])
            runs.append(
                {"seed": seed, "loss_task_domain": history, "validation": metrics}
            )
            print(arm, seed, round(metrics["macro_f1"], 4), flush=True)
        means = {
            k: float(np.mean([run["validation"][k] for run in runs]))
            for k in ("macro_f1", "auroc", "qwk", "ece", "brier")
        }
        print(arm, means, flush=True)
        save_result(
            f"{arm}.json",
            {
                "arm": arm,
                "recipe": recipe,
                "max_strength": maximum,
                "config": SETTINGS,
                "train_key": key,
                "torch": str(torch.__version__),
                "n_train": len(y),
                "n_val": len(val),
                "train_width_counts": torch.bincount(width_bins(width)).tolist(),
                "mean_validation": means,
                "runs": runs,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", choices=tuple(EXPERIMENTS), nargs="+", default=list(EXPERIMENTS)
    )
    train(parser.parse_args().arms)
