"""Matched Grouped v2 training with an adversarial field-width objective."""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from modules.diabetic_retinopathy.models.gradient_reversal import AdversarialHead
from modules.diabetic_retinopathy.training.adversary_steps import (
    alternating_logits,
    optimizers,
    width_loss,
)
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
ALTERNATING = {
    f"alt{steps}_{arm}": (arm, steps)
    for steps in (1, 5)
    for arm, (_, strength) in EXPERIMENTS.items()
    if strength
}
MULTISTEP = REPORT / "multistep"
CONDITIONAL = {
    f"cond_{base}": base
    for base in (*EXPERIMENTS, *ALTERNATING)
    if base.startswith("alt5_") or (base in EXPERIMENTS and EXPERIMENTS[base][1])
}
CONDITIONAL_DIR = REPORT / "conditional"


def report_directory(arm):
    if arm in CONDITIONAL:
        return CONDITIONAL_DIR
    return MULTISTEP if arm in ALTERNATING else OUTPUT


def setting(arm):
    pooled = CONDITIONAL.get(arm, arm)
    base, steps = ALTERNATING.get(pooled, (pooled, 0))
    config = {**SETTINGS, "alternating_steps": steps} if steps else SETTINGS
    if arm in CONDITIONAL:
        config = {**config, "width_condition": "source_grade"}
    return (*EXPERIMENTS[base], config)


def save_result(filename, data, *, directory=OUTPUT):
    directory.mkdir(exist_ok=True, parents=True)
    (directory / filename).write_text(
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
    recipe, maximum, config = setting(arm)
    steps = config.get("alternating_steps", 0)
    torch.manual_seed(seed)
    head = AdversarialHead(
        views["original"].shape[1],
        SETTINGS["hidden_dim"],
        grade_conditioned=arm in CONDITIONAL,
    )
    if steps:
        opt, domain_opt = optimizers(head, config["lr"], config["weight_decay"])
        opts = (opt, domain_opt)
    else:
        opt = torch.optim.AdamW(
            head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
        )
        opts = (opt,)
    schedules = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs) for o in opts
    ]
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
            grades = y[idx] if arm in CONDITIONAL else None
            opt.zero_grad(set_to_none=True)
            if steps:
                grade_logits, width_logits = alternating_logits(
                    head,
                    x,
                    bins[idx],
                    width_weight,
                    strength,
                    domain_opt,
                    steps,
                    grades=grades,
                )
            else:
                grade_logits, width_logits = head.paired_logits(
                    x, strength, grades=grades
                )
            ce = F.cross_entropy(grade_logits, y[idx].repeat(2), reduction="none")
            task = (ce.view(2, -1) * grade_weight[idx]).mean()
            if recipe == "consistent":
                task = task + SETTINGS["consistency"] * consistency(
                    *grade_logits.chunk(2)
                )
            # Weight against the whole training distribution, even for sparse minibatches.
            domain = width_loss(width_logits, bins[idx], width_weight)
            (task + domain).backward()
            opt.step()
            totals += np.array([task.item(), domain.item()]) * len(idx)
        for schedule in schedules:
            schedule.step()
        history.append((totals / len(y)).round(6).tolist())
    if steps:
        updates = epochs * ((len(y) + config["batch"] - 1) // config["batch"])
        for optimizer, expected in ((opt, updates), (domain_opt, steps * updates)):
            if not all(
                optimizer.state[p]["step"].item() == expected
                for group in optimizer.param_groups
                for p in group["params"]
            ):
                raise RuntimeError("Unexpected number of optimizer updates")
    return head.eval(), history


def metadata(arm, seed, key):
    recipe, maximum, config = setting(arm)
    return {
        "arm": arm,
        "seed": seed,
        "recipe": recipe,
        "max_strength": maximum,
        "train_key": key,
        "config": config,
    }


def load_grl(arm, seed, key):
    checkpoint = torch.load(
        WORK / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if checkpoint["metadata"] != metadata(arm, seed, key):
        raise ValueError("Mismatched GRL checkpoint")
    head = AdversarialHead(
        hidden_dim=SETTINGS["hidden_dim"], grade_conditioned=arm in CONDITIONAL
    )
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
        recipe, maximum, config = setting(arm)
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
                "config": config,
                "train_key": key,
                "torch": str(torch.__version__),
                "n_train": len(y),
                "n_val": len(val),
                "train_width_counts": torch.bincount(width_bins(width)).tolist(),
                "mean_validation": means,
                "runs": runs,
            },
            directory=report_directory(arm),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--arms", choices=(*EXPERIMENTS, *ALTERNATING, *CONDITIONAL), nargs="+"
    )
    group.add_argument(
        "--multistep", action="store_true", help="Train all eight alternating arms"
    )
    group.add_argument(
        "--conditional",
        action="store_true",
        help="Train all eight grade-conditioned arms",
    )
    args = parser.parse_args()
    arms = ALTERNATING if args.multistep else EXPERIMENTS
    train(args.arms or list(CONDITIONAL if args.conditional else arms))
