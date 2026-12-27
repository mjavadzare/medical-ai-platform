import base64
import hashlib
import io

import matplotlib
import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.transforms.transforms import get_val_transforms

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR",
]

REFERABLE_CLASSES = {
    "Moderate",
    "Severe",
    "Proliferative DR",
}

# Reconstructed from the historical seed-10 train partition (2,343 images).
LEGACY_PREPROCESSING = {
    "version": 1,
    "image_size": 224,
    "mean": [0.4122182318598316, 0.2199593459987613, 0.0729183221129084],
    "std": [0.2740443386058162, 0.14986040162228073, 0.08064349621735042],
}


def checkpoint_digest(path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_preprocessing(checkpoint: dict) -> dict:
    if "preprocessing" not in checkpoint and "split_sha256" not in checkpoint:
        return LEGACY_PREPROCESSING
    if not checkpoint.get("split_sha256"):
        raise ValueError("Missing split fingerprint")
    spec = checkpoint.get("preprocessing", {})
    if spec.get("version") != 1 or spec.get("image_size") != 224:
        raise ValueError("Unsupported checkpoint preprocessing")
    for name in ("mean", "std"):
        values = np.asarray(spec.get(name), dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid preprocessing {name}")
    if min(spec["std"]) <= 0:
        raise ValueError("Invalid preprocessing std")
    return spec


def create_inference_transform(image_size: int = 224, *, preprocessing: dict):
    if image_size != preprocessing["image_size"]:
        raise ValueError("Image size does not match the checkpoint")
    return get_val_transforms(preprocessing["mean"], preprocessing["std"], image_size)


def render_cam_overlay_base64(image: Image.Image, cam: torch.Tensor) -> str:
    """Blend a normalized [0, 1] CAM tensor over the RGB image and return Base64 PNG."""
    rgb_image = image.convert("RGB")
    cam_np = (cam.detach().cpu().numpy() * 255).astype(np.uint8)
    cam_resized = Image.fromarray(cam_np).resize(
        rgb_image.size, resample=Image.Resampling.BILINEAR
    )
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps["jet"]
    heatmap_rgb = (colormap(cam_norm)[:, :, :3] * 255).astype(np.float32)
    orig_rgb = np.asarray(rgb_image, dtype=np.float32)

    blended = np.clip(0.55 * orig_rgb + 0.45 * heatmap_rgb, 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(blended)

    buffer = io.BytesIO()
    overlay_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
