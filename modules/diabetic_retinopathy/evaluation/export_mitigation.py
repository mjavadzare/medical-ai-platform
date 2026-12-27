"""Reassemble one research checkpoint and check its logits against cached embeddings."""

import argparse

import torch

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.evaluation.compare_mitigation import load_head
from modules.diabetic_retinopathy.inference.predictor import DRPredictor
from modules.diabetic_retinopathy.training.frame_features import (
    PREPROCESSING,
    WORK,
    encoder,
    identity,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.mitigation import ARMS, CONFIG, SEEDS


def export(arm, seed):
    torch.set_num_threads(4)
    frames, digest = partitions()
    key = identity(frames["train"], "train", "original", digest)
    head = load_head(arm, seed, key)
    model = encoder()
    model.fc = head
    name = f"ResNet50_frozen_v2_{arm}_{seed}"
    path = WORK / f"{name}.pth"
    torch.save(
        {
            "model_name": name,
            "preprocessing": PREPROCESSING,
            "split_sha256": digest,
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "arm": arm,
            "config": CONFIG,
        },
        path,
    )
    del model
    predictor = DRPredictor(path, use_onnx=False)
    predictor.load()
    try:
        rows = frames["val"]
        validation = load_view(rows, "val", "original", digest)
        dataset = RetinopathyDataset(rows, predictor.transform)
        indices = list(range(0, len(rows), max(1, len(rows) // 16)))[:16]
        batch = torch.stack([dataset[index][0] for index in indices])
        with torch.no_grad():
            expected = head(validation["x"][indices])
            actual = predictor.model(batch.to(predictor.device)).cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        print(
            name,
            len(indices),
            "validation images, max logit difference",
            float((expected - actual).abs().max()),
        )
        print(path)
    finally:
        predictor.unload()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = parser.parse_args()
    export(args.arm, args.seed)
