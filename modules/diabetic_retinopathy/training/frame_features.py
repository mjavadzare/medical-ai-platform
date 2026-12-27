"""Extract frozen ImageNet features for the grouped v2 mitigation experiment."""

import argparse
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.evaluation.frame_probe import (
    METADATA,
    ROOT,
    silhouette,
    training_rows,
)
from modules.diabetic_retinopathy.evaluation.frame_sensitivity import (
    OUTLINE_COLOR,
    exterior,
)
from modules.diabetic_retinopathy.inference.preprocessing import checkpoint_digest

WORK = ROOT / "data/processed/diabetic_retinopathy/mitigation"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
DIGEST = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
PREPROCESSING = {
    "version": 1,
    "image_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
VIEWS = {
    "train": ("original", "background", "scale"),
    "val": ("original", "gray_32", "gray_96", "scale", "outline"),
}


def partitions():
    manifest = pd.read_csv(METADATA, dtype={"id_code": str, "group_id": str})
    train, digest = training_rows(manifest)
    val = manifest.loc[manifest.role.eq("primary") & manifest.split.eq("val")]
    return {"train": train, "val": val}, digest


def identity(rows, split, view, digest):
    if (
        view not in VIEWS[split]
        or not (rows.split.eq(split) & rows.role.eq("primary")).all()
    ):
        raise ValueError("Unexpected partition or view")
    ids = "\n".join(rows.id_code)
    return {
        "split_sha256": digest,
        "ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "split": split,
        "view": view,
        "weights": DIGEST,
        "preprocessing": PREPROCESSING,
        "version": 1,
    }


def render(rgb, mask, split, view, rng):
    if view == "original":
        return rgb
    if view == "outline":
        field = silhouette(rgb, 25)[1]
        return field[..., None] * np.asarray(OUTLINE_COLOR, np.uint8)
    if view == "scale":
        side = int(rng.integers(180, 213)) if split == "train" else 196
        start = (224 - side) // 2
        canvas = np.zeros_like(rgb)
        canvas[start : start + side, start : start + side] = cv.resize(
            rgb, (side, side), interpolation=cv.INTER_AREA
        )
        return canvas
    level = (
        int(rng.integers(12, 81))
        if view == "background"
        else int(view.removeprefix("gray_"))
    )
    edited = rgb.copy()
    edited[mask] = level
    return edited


def encoder():
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name
    if not path.exists():
        WEIGHTS.get_state_dict(check_hash=True)
    if checkpoint_digest(path) != DIGEST:
        raise ValueError("Unexpected ImageNet weights")
    model = resnet50(weights=WEIGHTS)
    model.fc = torch.nn.Identity()
    return model.requires_grad_(False).eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def extract(model, rows, split, view, digest):
    key = identity(rows, split, view, digest)
    rng = np.random.default_rng(10)
    dataset = RetinopathyDataset(rows)
    widths, eligible, features = [], [], []
    mean, std = [torch.tensor(PREPROCESSING[k]) for k in ("mean", "std")]
    for start in range(0, len(dataset), 16):
        images = []
        for i in range(start, min(len(dataset), start + 16)):
            rgb = np.asarray(dataset[i][0])
            if rgb.shape != (224, 224, 3):
                raise ValueError("Expected 224x224 RGB")
            mask = exterior(rgb)
            widths.append(silhouette(rgb, 25)[0][2])
            eligible.append(bool(mask.any()))
            images.append(render(rgb, mask, split, view, rng))
        batch = (torch.from_numpy(np.stack(images)).float() / 255 - mean) / std
        features.append(model(batch.permute(0, 3, 1, 2)))
        if start % 512 == 0:
            print(split, view, start + len(images), "/", len(rows), flush=True)
    return {
        "key": key,
        "x": torch.cat(features),
        "width": torch.tensor(widths),
        "eligible": torch.tensor(eligible),
    }


def load_view(rows, split, view, digest):
    path = WORK / f"{split}_{view}.pt"
    data = torch.load(path, weights_only=True, map_location="cpu")
    if (
        data["key"] != identity(rows, split, view, digest)
        or data["x"].shape != (len(rows), 2048)
        or not torch.isfinite(data["x"]).all()
    ):
        raise ValueError(f"Stale or invalid feature cache: {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("original", "interventions", "all"), default="all"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    frames, digest = partitions()
    model = encoder()
    WORK.mkdir(parents=True, exist_ok=True)
    for split, rows in frames.items():
        for view in VIEWS[split]:
            if args.stage != "all" and (view == "original") != (
                args.stage == "original"
            ):
                continue
            result = extract(model, rows, split, view, digest)
            path = WORK / f"{split}_{view}.pt"
            torch.save(result, path)
            load_view(rows, split, view, digest)
            print("Saved", path, flush=True)


if __name__ == "__main__":
    main()
