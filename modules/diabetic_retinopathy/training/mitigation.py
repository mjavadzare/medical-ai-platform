"""Fit matched linear heads on frozen Grouped v2 embeddings."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score

from modules.diabetic_retinopathy.training.frame_features import (
    DIGEST,
    PREPROCESSING,
    ROOT,
    WORK,
    load_view,
    partitions,
)

REPORT = ROOT / "reports/shortcut_mitigation"
ARMS = ("baseline", "width", "background", "scale", "mixed", "consistent")
SEEDS = (10, 20, 30, 40, 50)
CONFIG = {
    "epochs": 30,
    "batch": 64,
    "lr": 0.003,
    "weight_decay": 0.01,
    "consistency": 0.2,
}
BINS = ("lt170", "170_189", "ge190")


def width_bins(width):
    return (width >= 170).long() + (width >= 190).long()


def sample_weights(y, width, rebalance):
    counts = torch.bincount(y, minlength=5)
    if len(counts) != 5 or not counts.all():
        raise ValueError("Need all five training grades")
    weights = counts[y].float().rsqrt()
    if rebalance:
        groups = width_bins(width)
        marginal = torch.bincount(groups, minlength=3) / len(y)
        for grade in range(5):
            subset = y == grade
            bins = groups[subset]
            conditional = torch.bincount(bins, minlength=3) / counts[grade]
            ratio = (marginal[bins] / conditional[bins]).clamp(0.25, 4)
            weights[subset] *= ratio / ratio.mean()
    return weights / weights.mean()


def partner(arm, epoch):
    if arm in ("baseline", "width"):
        return "original"
    if arm in ("mixed", "consistent"):
        return ("background", "scale")[epoch % 2]
    if arm not in ARMS:
        raise ValueError("Unknown method")
    return arm


def consistency(a, b):
    diff = a - b
    return (diff - diff.mean(dim=1, keepdim=True)).square().mean()


def fit(views, y, width, arm, seed, *, epochs=CONFIG["epochs"]):
    torch.manual_seed(seed)
    model = torch.nn.Linear(views["original"].size(1), 5)
    opt = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weights = sample_weights(y, width, arm == "width")
    order = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        other = views[partner(arm, epoch)]
        total = 0.0
        for idx in torch.randperm(len(y), generator=order).split(CONFIG["batch"]):
            x = torch.cat((views["original"][idx], other[idx]))
            logits = model(x)
            ce = F.cross_entropy(logits, y[idx].repeat(2), reduction="none")
            loss = (ce.view(2, -1) * weights[idx]).mean()
            if arm == "consistent":
                loss = loss + CONFIG["consistency"] * consistency(*logits.chunk(2))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        schedule.step()
        history.append(round(total / len(y), 6))
    return model.eval(), history


def ece(y, p):
    confidence = p.max(1)
    correct = (p.argmax(1) == y).astype(float)
    bins = np.minimum((confidence * 10).astype(int), 9)
    return np.abs(np.bincount(bins, weights=correct - confidence)).sum() / len(y)


def clean_metrics(y, p, width):
    pred = p.argmax(1)
    score = p[:, 2:].sum(1)
    metrics = {
        "macro_f1": f1_score(
            y, pred, labels=range(5), average="macro", zero_division=0
        ),
        "qwk": cohen_kappa_score(y, pred, labels=list(range(5)), weights="quadratic"),
        "auroc": roc_auc_score(y >= 2, score),
        "ece": ece(y, p),
        "brier": np.square(p - np.eye(5)[y]).sum(1).mean(),
    }
    bins = width_bins(width).numpy()
    strata = {}
    for i, name in enumerate(BINS):
        keep = bins == i
        target = y[keep] >= 2
        strata[name] = {
            "n": int(keep.sum()),
            "positive": int(target.sum()),
            "auroc": float(roc_auc_score(target, score[keep]))
            if len(np.unique(target)) == 2
            else None,
            "accuracy": float((pred[keep] == y[keep]).mean()) if keep.any() else None,
        }
    return {
        **{k: float(v) for k, v in metrics.items()},
        "confusion": confusion_matrix(y, pred, labels=range(5)).tolist(),
        "width": strata,
    }


def predict(head, x):
    with torch.no_grad():
        return head(x).double().softmax(1).numpy()


def write_report(name, result):
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / name).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run(arms):
    torch.set_num_threads(1)
    frames, digest = partitions()
    train = frames["train"]
    val = frames["val"]
    original = load_view(train, "train", "original", digest)
    validation = load_view(val, "val", "original", digest)
    y = torch.tensor(train.diagnosis.to_numpy(), dtype=torch.long)
    views = {"original": original["x"]}
    for arm in arms:
        for epoch in (0, 1):
            view = partner(arm, epoch)
            if view not in views:
                views[view] = load_view(train, "train", view, digest)["x"]
        runs = []
        for seed in SEEDS:
            head, history = fit(views, y, original["width"], arm, seed)
            checkpoint = {
                "train_key": original["key"],
                "seed": seed,
                "arm": arm,
                "config": CONFIG,
                "head": head.state_dict(),
            }
            torch.save(checkpoint, WORK / f"{arm}_{seed}.pt")
            probs = predict(head, validation["x"])
            metrics = clean_metrics(
                val.diagnosis.to_numpy(), probs, validation["width"]
            )
            runs.append({"seed": seed, "training_loss": history, "validation": metrics})
        means = {
            key: float(np.mean([r["validation"][key] for r in runs]))
            for key in ("macro_f1", "qwk", "auroc", "ece", "brier")
        }
        print(arm, means, flush=True)
        write_report(
            f"{arm}.json",
            {
                "arm": arm,
                "config": CONFIG,
                "torch": str(torch.__version__),
                "encoder": "ResNet50 IMAGENET1K_V2 frozen",
                "weights_sha256": DIGEST,
                "preprocessing": PREPROCESSING,
                "split_sha256": digest,
                "n_train": len(train),
                "n_val": len(val),
                "mean_validation": means,
                "runs": runs,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    run(parser.parse_args().arms)
