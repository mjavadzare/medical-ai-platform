"""Train matched ordinal and severity-aware heads on the existing feature cache."""

import argparse
import json

import numpy as np
import torch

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
)
from modules.diabetic_retinopathy.training.ordinal import (
    OBJECTIVES,
    make_head,
    view_losses,
)

OUTPUT = REPORT / "ordinal"
METHODS = {
    f"ord_{prefix}_{loss}": (recipe, loss)
    for prefix, recipe in (("plain", "baseline"), ("paired", "consistent"))
    for loss in OBJECTIVES
}


def spec(arm):
    recipe, objective = METHODS[arm]
    return {**CONFIG, "recipe": recipe, "objective": objective, "version": 1}


def fit(views, y, width, recipe, objective, seed, *, epochs=CONFIG["epochs"]):
    torch.manual_seed(seed)
    original = views["original"]
    head = make_head(original.size(1), objective)
    opt = torch.optim.AdamW(
        head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = sample_weights(y, width, False)
    order = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        other = views[partner(recipe, epoch)]
        total = 0.0
        for idx in torch.randperm(len(y), generator=order).split(CONFIG["batch"]):
            x = torch.cat((original[idx], other[idx]))
            losses, logits = view_losses(head, x, y[idx].repeat(2), objective)
            loss = (losses.view(2, -1) * weights[idx]).mean()
            if recipe == "consistent":
                loss = loss + CONFIG["consistency"] * consistency(*logits.chunk(2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        schedule.step()
        if not np.isfinite(total):
            raise ValueError("Nonfinite training loss")
        history.append(round(total / len(y), 6))
    return head.eval(), history


def load_ordinal(arm, seed, key):
    checkpoint = torch.load(
        WORK / f"{arm}_{seed}.pt", map_location="cpu", weights_only=True
    )
    if (
        checkpoint["train_key"] != key
        or checkpoint["config"] != spec(arm)
        or checkpoint["arm"] != arm
        or checkpoint["seed"] != seed
    ):
        raise ValueError("Unexpected ordinal checkpoint")
    head = make_head(2048, METHODS[arm][1])
    head.load_state_dict(checkpoint["head"])
    return head.eval()


def train(arms):
    torch.set_num_threads(1)
    frames, digest = partitions()
    rows, val = frames["train"], frames["val"]
    source = load_view(rows, "train", "original", digest)
    validation = load_view(val, "val", "original", digest)
    y = torch.tensor(rows.diagnosis.to_numpy(), dtype=torch.long)
    views = {"original": source["x"]}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for arm in arms:
        recipe, objective = METHODS[arm]
        for epoch in (0, 1):
            name = partner(recipe, epoch)
            if name not in views:
                data = load_view(rows, "train", name, digest)
                if not torch.equal(data["width"], source["width"]):
                    raise ValueError("Source width mismatch")
                views[name] = data["x"]
        runs = []
        for seed in SEEDS:
            head, history = fit(views, y, source["width"], recipe, objective, seed)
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
            restored = load_ordinal(arm, seed, source["key"])
            p = predict(restored, validation["x"])
            np.testing.assert_array_equal(p, predict(head, validation["x"]))
            metrics = clean_metrics(val.diagnosis.to_numpy(), p, validation["width"])
            runs.append({"seed": seed, "training_loss": history, "validation": metrics})
            print(arm, seed, round(metrics["macro_f1"], 4), flush=True)
        result = {
            "arm": arm,
            "config": spec(arm),
            "train_key": source["key"],
            "torch": str(torch.__version__),
            "n_train": len(y),
            "n_val": len(val),
            "mean_validation": {
                k: float(np.mean([r["validation"][k] for r in runs]))
                for k in ("macro_f1", "auroc", "qwk", "ece", "brier")
            },
            "runs": runs,
        }
        (OUTPUT / f"{arm}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", choices=tuple(METHODS), nargs="+", default=list(METHODS)
    )
    train(parser.parse_args().arms)
