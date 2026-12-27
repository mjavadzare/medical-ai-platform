"""Check training cache parity, then time frozen encoders on one CPU image."""

import platform
from time import perf_counter_ns

import numpy as np
import torch

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.training.foundation_features import (
    MODELS,
    Encoder,
    load_features,
)
from modules.diabetic_retinopathy.training.frame_features import (
    PREPROCESSING,
    encoder,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.train_foundation import OUTPUT
from modules.diabetic_retinopathy.training.train_grl import save_result

WARMUP = 10
REPEATS = 50


@torch.no_grad()
def measure(model, batch, expected):
    output = model(batch)
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=1e-4)
    image = batch[:1]
    for _ in range(WARMUP):
        model(image)
    timings = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        model(image)
        timings.append((perf_counter_ns() - start) / 1e6)
    return {
        "max_abs_error": float((output - expected).abs().max()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "median_ms": round(float(np.median(timings)), 3),
        "p95_ms": round(float(np.percentile(timings, 95)), 3),
    }


def benchmark():
    torch.set_num_threads(4)
    frames, digest = partitions()
    rows = frames["train"]
    dataset = RetinopathyDataset(rows)
    images = torch.from_numpy(np.stack([np.asarray(dataset[i][0]) for i in range(16)]))
    mean, std = [torch.tensor(PREPROCESSING[k]) for k in ("mean", "std")]
    batch = ((images.float() / 255 - mean) / std).permute(0, 3, 1, 2)
    results = {}
    for name in ("resnet50", *MODELS):
        args = (rows, "train", "original", digest)
        if name == "resnet50":
            model, data = encoder(), load_view(*args)
        else:
            model, data = Encoder(name), load_features(name, *args)
        results[name] = measure(model, batch, data["x"][:16])
        print(name, results[name], flush=True)
    save_result(
        "cpu.json",
        {
            "split_sha256": digest,
            "parity_rows": 16,
            "device": "cpu",
            "threads": 4,
            "platform": platform.system(),
            "torch": str(torch.__version__),
            "batch": 1,
            "warmup": WARMUP,
            "timed": REPEATS,
            "encoders": results,
        },
        directory=OUTPUT,
    )


if __name__ == "__main__":
    benchmark()
