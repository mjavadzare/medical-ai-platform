"""Fit matched linear heads using the cached frozen encoder readouts."""

import argparse
import json

import numpy as np
import torch

from modules.diabetic_retinopathy.training import mitigation, train_ordinal
from modules.diabetic_retinopathy.training.foundation_features import (
    CACHE,
    load_features,
)
from modules.diabetic_retinopathy.training.frame_features import (
    VIEWS,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.mitigation import (
    CONFIG,
    REPORT,
    SEEDS,
    clean_metrics,
    predict,
)
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = REPORT / "foundation"
READOUTS = {
    "resnet50": ("resnet50", None),
    "convnextv2": ("convnextv2", None),
    "dinov2_cls": ("dinov2", 0),
    "dinov2_patch": ("dinov2", 1),
    "dinov3_cls": ("dinov3", 0),
    "dinov3_patch": ("dinov3", 1),
}
CONTROLS = (
    "baseline",
    "width",
    "background",
    "consistent",
    "ord_paired_cost",
    "ord_paired_cdf2",
)
SCALED = "scaled_consistent"


def arms(readout):
    return (SCALED,) if readout == "resnet50" else (*CONTROLS, SCALED)


def spec(readout, arm, key):
    if arm not in arms(readout):
        raise ValueError("Unexpected readout and training recipe")
    return {
        "readout": readout,
        "arm": arm,
        "train_key": key,
        "training": train_ordinal.spec(arm) if arm in train_ordinal.METHODS else CONFIG,
        "centered_rms_norm": 10 if arm == SCALED else None,
    }


def load_inputs(readout, frames, digest):
    name, part = READOUTS[readout]
    views = {}
    for split, names in VIEWS.items():
        views[split] = {}
        source = load_view(frames[split], split, "original", digest)
        for view in names:
            args = (frames[split], split, view, digest)
            ref = source if view == "original" else load_view(*args)
            data = ref if name == "resnet50" else load_features(name, *args)
            for k in ("width", "eligible"):
                if not torch.equal(data[k], ref[k]) or (
                    view != "original" and not torch.equal(data[k], source[k])
                ):
                    raise ValueError("Source view metadata mismatch")
            if view == "original" and split == "train":
                key = data["key"]
                widths = data["width"]
            x = data["x"]
            views[split][view] = (
                x if part is None else x.chunk(2, dim=1)[part].contiguous()
            )
    return key, widths, views


def scaling(train):
    center = train.mean(0)
    norm = (train - center).square().sum(1).mean().sqrt()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Degenerate training features")
    return center, 10 / norm


def transform(views, stats):
    if stats is None:
        return views
    center, multiplier = stats
    return {k: (x - center) * multiplier for k, x in views.items()}


def fit(arm, train, y, widths, seed, **kwargs):
    if arm in train_ordinal.METHODS:
        recipe, objective = train_ordinal.METHODS[arm]
        return train_ordinal.fit(train, y, widths, recipe, objective, seed, **kwargs)
    recipe = "consistent" if arm == SCALED else arm
    return mitigation.fit(train, y, widths, recipe, seed, **kwargs)


def checkpoint(readout, arm, seed):
    return CACHE / f"{readout}_{arm}_{seed}.pt"


def restore(readout, arm, seed, key, features):
    state = torch.load(
        checkpoint(readout, arm, seed), map_location="cpu", weights_only=True
    )
    if state["spec"] != spec(readout, arm, key) or state["seed"] != seed:
        raise ValueError("Unexpected foundation checkpoint")
    stats = state["scaling"]
    if arm == SCALED:
        if (
            stats is None
            or len(stats) != 2
            or not all(
                torch.equal(a, b) for a, b in zip(stats, scaling(features), strict=True)
            )
        ):
            raise ValueError("Mismatched training-only scaling")
    elif stats is not None:
        raise ValueError("Unexpected scaling")
    head = torch.nn.Linear(features.size(1), 5)
    head.load_state_dict(state["head"])
    return head.eval(), stats


def train(readouts):
    torch.set_num_threads(1)
    frames, digest = partitions()
    y = torch.tensor(frames["train"].diagnosis.to_numpy(), dtype=torch.long)
    val_y = frames["val"].diagnosis.to_numpy()
    val_width = load_view(frames["val"], "val", "original", digest)["width"]
    CACHE.mkdir(parents=True, exist_ok=True)
    for readout in readouts:
        key, widths, views = load_inputs(readout, frames, digest)
        source = views["train"]["original"]
        results = {}
        for arm in arms(readout):
            stats = scaling(source) if arm == SCALED else None
            inputs = transform(views["train"], stats)
            validation = {"original": views["val"]["original"]}
            config = spec(readout, arm, key)
            runs = []
            for seed in SEEDS:
                head, history = fit(arm, inputs, y, widths, seed)
                torch.save(
                    {
                        "head": head.state_dict(),
                        "spec": config,
                        "seed": seed,
                        "scaling": stats,
                    },
                    checkpoint(readout, arm, seed),
                )
                loaded, saved = restore(readout, arm, seed, key, source)
                p = predict(loaded, transform(validation, saved)["original"])
                np.testing.assert_array_equal(
                    p, predict(head, transform(validation, stats)["original"])
                )
                metrics = clean_metrics(val_y, p, val_width)
                runs.append(
                    {"seed": seed, "training_loss": history, "validation": metrics}
                )
            results[arm] = {"spec": config, "runs": runs}
            print(
                readout,
                arm,
                "F1",
                round(np.mean([r["validation"]["macro_f1"] for r in runs]), 4),
                flush=True,
            )
        save_result(
            f"{readout}.json",
            {
                "torch": str(torch.__version__),
                "n_train": len(y),
                "n_val": len(val_y),
                "features": source.size(1),
                "arms": results,
            },
            directory=OUTPUT,
        )


def read_report(readout):
    return json.loads((OUTPUT / f"{readout}.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--readouts", nargs="+", choices=tuple(READOUTS), default=list(READOUTS)
    )
    train(parser.parse_args().readouts)
