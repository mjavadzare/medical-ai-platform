"""Reconstruct the prior held-out perturbations and verify every embedding hash."""

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import ood_data
from modules.diabetic_retinopathy.evaluation import shift_stress as stress
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import robust_data as banks

KINDS = stress.VARIANTS[1:]


def verify(raw, expected, n):
    for name in data.ENCODERS:
        if (
            raw[name].shape != (n, ood_data.ff.MODELS[name]["width"])
            or oof.digest(raw[name]) != expected[name]
            or not torch.isfinite(raw[name]).all()
        ):
            raise ValueError("Changed stress features")


def path(kind):
    return banks.CACHE / f"validation_{kind}.pt"


def load(kind, previous, n):
    raw = torch.load(path(kind), weights_only=True, map_location="cpu")
    verify(raw, previous["variants"][kind]["hashes"], n)
    return raw


def prepare():
    torch.set_num_threads(4)
    banks.CACHE.mkdir(exist_ok=True, parents=True)
    previous = oof.study.read(stress.frames.OUTPUT / "stress.json")
    _, raw, y = data.validation()
    n = len(y) * 4
    verify(raw, previous["variants"]["original"]["hashes"], n)
    images = stress.frames.source_images()
    models = {name: ood_data.ff.Encoder(name) for name in data.ENCODERS}
    for kind in KINDS:
        if not path(kind).exists():
            batch = np.stack([stress.transform(im, kind) for im in images])
            features = {}
            for name, model in models.items():
                print("Held-out", kind, name, flush=True)
                features[name] = ood_data.encode(model, batch, name)
            verify(features, previous["variants"][kind]["hashes"], n)
            torch.save(features, path(kind))
        load(kind, previous, n)
        print("Verified", kind, flush=True)


if __name__ == "__main__":
    prepare()
