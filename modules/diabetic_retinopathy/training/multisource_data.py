"""Prepare the second training source, keeping the IDRiD test partition out."""

import json

import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import idrid
from modules.diabetic_retinopathy.training.frame_features import ROOT, WORK

CACHE = WORK / "multisource"
OUTPUT = ROOT / "reports/multisource"


def audit():
    return json.loads((idrid.OUTPUT / "audit.json").read_text(encoding="utf-8"))


def selected(keep, parts):
    return keep & (parts == "train")


def prepare():
    info, images, y, parts, keep = idrid.cohort()
    if info != audit():
        raise ValueError("Different IDRiD audit")
    mask = selected(keep, parts)
    print("IDRiD training images", mask.sum(), np.bincount(y[mask]), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = [idrid.fingerprints(Image.fromarray(im)) for im in images[mask]]
    torch.save(
        {
            "audit": info,
            "mask": torch.tensor(mask),
            "y": torch.tensor(y[mask]).long(),
            "keys": keys,
        },
        CACHE / "second.pt",
    )


def second():
    data = torch.load(CACHE / "second.pt", weights_only=True, map_location="cpu")
    info = audit()
    n = sum(info["grades"]["train"])
    mask = data["mask"]
    if (
        data["audit"] != info
        or mask.dtype != torch.bool
        or mask.shape != (info["n"],)
        or mask[n:].any()
        or mask.sum() != len(data["y"])
        or len(data["keys"]) != len(data["y"])
    ):
        raise ValueError("Stale second source")
    return data


if __name__ == "__main__":
    prepare()
