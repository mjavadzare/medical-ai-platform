"""Paired background interventions for the historical ResNet50, within v2 train."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.models import resnet50

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.evaluation.frame_probe import (
    METADATA,
    REPORT_DIR,
    ROOT,
    silhouette,
    training_rows,
)
from modules.diabetic_retinopathy.inference.preprocessing import (
    checkpoint_digest,
    checkpoint_preprocessing,
    create_inference_transform,
)

NAME = "ResNet50_layer3_layer4_ft_bn_frozen_focal"
CHECKPOINT = (
    ROOT
    / "modules/diabetic_retinopathy/artifacts/checkpoints"
    / NAME
    / f"{NAME}_best_model.pth"
)
# Only this historical checkpoint has the audited holdout provenance.
LEGACY_SHA256 = "e60ba2549a52b08fcaa581505a140140a6797a8cf0483885ff4cf532db36e49c"
TEMPERATURE = 0.9196
FILLS = (0, 8, 32, 96)
OUTLINE_COLOR = (105, 56, 19)


def exterior(rgb):
    """Only near-black, edge-connected pixels away from the estimated field."""
    _, field = silhouette(rgb, 10)
    intensity = rgb.max(axis=2)
    nearby_max = cv.dilate(intensity, np.ones((11, 11), np.uint8))
    dark = (field == 0) & (intensity <= 5) & (nearby_max <= 10)
    _, labels = cv.connectedComponents(dark.astype(np.uint8), connectivity=4)
    edges = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return dark & np.isin(labels, np.unique(edges))


def variants(rgb):
    mask = exterior(rgb)
    samples = {"original": rgb}
    for level in FILLS:
        edited = rgb.copy()
        edited[mask] = level
        samples[f"gray_{level}"] = edited
    # Separate destructive control: no original color or texture is supplied.
    _, field = silhouette(rgb, 25)
    samples["outline_only"] = field[:, :, None] * np.array(
        OUTLINE_COLOR, dtype=np.uint8
    )
    return samples, mask.mean()


def paired_metrics(original, modified):
    before = original.argmax(1)
    after = modified.argmax(1)
    # The API's binary flag thresholds the argmax grade, not the summed probability.
    delta = modified[:, 2:].sum(1) - original[:, 2:].sum(1)
    return {
        "n": len(delta),
        "grade_flips": int((before != after).sum()),
        "flag_off_to_on": int(((before < 2) & (after >= 2)).sum()),
        "flag_on_to_off": int(((before >= 2) & (after < 2)).sum()),
        "mean_delta_p_ge2": round(float(delta.mean()), 6),
        "mean_abs_delta_p_ge2": round(float(np.abs(delta).mean()), 6),
        "p95_abs_delta_p_ge2": round(float(np.quantile(np.abs(delta), 0.95)), 6),
        "abs_delta_ge_10pp": int((np.abs(delta) >= 0.1).sum()),
        "mean_total_variation": round(
            float(np.abs(original - modified).sum(1).mean() / 2), 6
        ),
    }


def summarize(predictions, fractions, grades):
    base = predictions["original"]
    changed = fractions > 0
    if not changed.any():
        raise ValueError("No eligible exterior pixels")
    interventions = {}
    for level in FILLS:
        key = f"gray_{level}"
        modified = predictions[key]
        if not np.allclose(base[~changed], modified[~changed], atol=1e-5):
            raise ValueError("Negative control failed on unchanged inputs")
        interventions[key] = {
            "all": paired_metrics(base, modified),
            "eligible": paired_metrics(base[changed], modified[changed]),
        }
    return {
        "n": len(grades),
        "grade_counts": np.bincount(grades, minlength=5).tolist(),
        "eligible_images": int(changed.sum()),
        "median_eligible_fraction": round(float(np.median(fractions)), 6),
        "interventions": interventions,
        "auroc_p_ge2": {
            key: round(roc_auc_score(grades >= 2, values[:, 2:].sum(1)), 6)
            for key, values in predictions.items()
        },
    }


@torch.inference_mode()
def run(model, transform, train):
    predictions = []
    fractions = []
    names = None
    dataset = RetinopathyDataset(train)
    for i, (image, _) in enumerate(dataset):
        samples, fraction = variants(np.asarray(image))
        fractions.append(fraction)
        names = list(samples)
        batch = torch.stack([transform(Image.fromarray(x)) for x in samples.values()])
        logits = model(batch.contiguous(memory_format=torch.channels_last))
        predictions.append(torch.softmax(logits / TEMPERATURE, dim=1).double().numpy())
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(train)}", flush=True)
    stack = np.stack(predictions)
    return summarize(
        {name: stack[:, i] for i, name in enumerate(names)},
        np.asarray(fractions),
        train.diagnosis.to_numpy(),
    )


def verify_weights(path):
    digest = checkpoint_digest(path)
    if digest != LEGACY_SHA256:
        raise ValueError(
            "Unknown checkpoint. Verify its training split before this audit."
        )
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument(
        "--output", type=Path, default=REPORT_DIR / "frame_sensitivity.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    train, fingerprint = training_rows(
        pd.read_csv(METADATA, dtype={"id_code": str}), legacy_holdout=True
    )
    digest = verify_weights(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "split_sha256" in checkpoint or "preprocessing" in checkpoint:
        raise ValueError("This audit requires the original legacy ResNet50 weights")
    spec = checkpoint_preprocessing(checkpoint)
    model = resnet50(weights=None, num_classes=5)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval().to(memory_format=torch.channels_last)
    result = {
        "model": NAME,
        "checkpoint_sha256": digest,
        "split_sha256": fingerprint,
        "partition": "v2 train primary, whole group in legacy test",
        "temperature": TEMPERATURE,
        "torch": str(torch.__version__),
        "opencv": cv.__version__,
        "outline_rgb": OUTLINE_COLOR,
        **run(model, create_inference_transform(preprocessing=spec), train),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Audited {len(train)} images")


if __name__ == "__main__":
    main()
