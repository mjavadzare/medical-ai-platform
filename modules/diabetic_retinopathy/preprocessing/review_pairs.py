"""Recheck linked APTOS candidates without changing the training manifest."""

import hashlib
from functools import lru_cache

import cv2 as cv
import numpy as np
import pandas as pd
from PIL import Image

from modules.diabetic_retinopathy.preprocessing.prepare_data import (
    METADATA,
    ROOT,
    green_detail,
)

REPORTS = ROOT / "reports/data_audit"


@lru_cache(maxsize=160)
def inspect_image(path, digest):
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"))
    if hashlib.sha256(rgb.tobytes()).hexdigest() != digest:
        raise ValueError(f"Image differs from manifest: {path}")
    # Reject the black surround and a nine-pixel safety margin inside the field.
    mask = cv.erode((rgb[:, :, 0] > 25).astype(np.uint8), np.ones((19, 19), np.uint8))
    mask[:10, :] = mask[-10:, :] = mask[:, :10] = mask[:, -10:] = 0
    green = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(rgb[:, :, 1])
    return rgb, mask, green_detail(path), green


@lru_cache(maxsize=320)
def features(path, digest, mirror=False):
    _, mask, _, green = inspect_image(path, digest)
    if mirror:
        green, mask = cv.flip(green, 1), cv.flip(mask, 1)
    keypoints, descriptors = cv.SIFT_create(contrastThreshold=0.012).detectAndCompute(
        green, mask
    )
    return np.array([k.pt for k in keypoints], np.float32), descriptors


def count_inliers(left, right):
    """SIFT ratio test followed by a rotation, translation and uniform-scale fit."""
    x, u = left
    y, v = right
    if len(x) < 3 or len(y) < 3:
        return 0
    matches = [
        (m.queryIdx, m.trainIdx)
        for m, n in cv.BFMatcher(cv.NORM_L2).knnMatch(u, v, k=2)
        if m.distance < 0.75 * n.distance
    ]
    if len(matches) < 3:
        return 0
    a, b = zip(*matches)
    matrix, inliers = cv.estimateAffinePartial2D(
        x[list(a)], y[list(b)], method=cv.RANSAC, ransacReprojThreshold=2
    )
    return int(inliers.sum()) if matrix is not None else 0


def review_pair(a, b):
    left = (ROOT / a.file_path, a.rgb_sha256)
    right = (ROOT / b.file_path, b.rgb_sha256)
    x, mask_a, detail_a, _ = inspect_image(*left)
    y, mask_b, detail_b, _ = inspect_image(*right)
    delta = cv.absdiff(x, y)
    common = (mask_a & mask_b)[40:184, 40:184].ravel().astype(bool)
    u, v = detail_a[common], detail_b[common]
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    score = float(u @ v / norm) if norm else np.nan
    direct = count_inliers(features(*left), features(*right))
    mirrored = count_inliers(features(*left), features(*right, mirror=True))
    # Descriptive rules for this audit only. Never use grades to decide similarity.
    if not delta.any():
        verdict = "exact"
    elif score >= 0.95 and direct >= 30 and delta.mean() <= 2:
        verdict = "likely_same_photo"
    elif score < 0.4 and max(direct, mirrored) < 10:
        verdict = "no_match"
    else:
        verdict = "uncertain"
    return {
        "verdict": verdict,
        "masked_similarity": round(score, 6),
        "sift_inliers": direct,
        "mirrored_inliers": mirrored,
        "different_pixels": int(np.any(delta, axis=2).sum()),
        "mean_abs_rgb_255": round(float(delta.mean()), 6),
        "max_abs_rgb_255": int(delta.max()),
        "grade_a": a.diagnosis,
        "grade_b": b.diagnosis,
        "grade_conflict": a.diagnosis != b.diagnosis,
        "legacy_split_a": a.legacy_split,
        "legacy_split_b": b.legacy_split,
        "v1_split_a": a.v1_split,
        "v1_split_b": b.v1_split,
    }


def main():
    cv.setNumThreads(1)
    images = pd.read_csv(METADATA, dtype={"id_code": str}).set_index("id_code")
    if not images.index.is_unique:
        raise ValueError("Duplicate image ID in manifest")
    pairs = pd.read_csv(REPORTS / "near_pairs.csv")
    linked = pairs[pairs.candidate].sort_values(
        ["similarity", "id_a", "id_b"], ascending=[False, True, True]
    )
    rows = []
    for number, pair in enumerate(linked.itertuples(), 1):
        result = review_pair(images.loc[pair.id_a], images.loc[pair.id_b])
        rows.append(
            {
                "pair": number,
                "id_a": pair.id_a,
                "id_b": pair.id_b,
                "original_similarity": pair.similarity,
                **result,
            }
        )
    review = pd.DataFrame(rows)
    review.to_csv(REPORTS / "near_pair_review.csv", index=False)
    print(review.verdict.value_counts())


if __name__ == "__main__":
    main()
