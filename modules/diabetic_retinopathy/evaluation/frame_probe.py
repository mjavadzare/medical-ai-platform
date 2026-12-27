"""Measure label information in the field outline alone, on Grouped v2 training rows."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.datasets.factory import validate_manifest
from modules.diabetic_retinopathy.preprocessing.prepare_data import METADATA, ROOT

REPORT_DIR = ROOT / "reports" / "shortcut_audit"
SEED = 10
N_FOLDS = 5
FOREST = {"n_estimators": 150, "min_samples_leaf": 5, "random_state": SEED, "n_jobs": 1}


def training_rows(manifest, *, legacy_holdout=False):
    """Filter before opening any images. Never fall back to a historical split."""
    if not {"role", "label_conflict", "v1_split"}.issubset(manifest):
        raise ValueError("Grouped v2 manifest required")
    fingerprint = validate_manifest(manifest)
    keep = manifest.role.eq("primary") & manifest.split.eq("train")
    if legacy_holdout:
        # Include aliases in this check even if they have been marked redundant.
        keep &= (
            manifest.legacy_split.eq("test").groupby(manifest.group_id).transform("all")
        )
    rows = manifest.loc[keep].copy()
    if rows.empty or not rows.group_id.is_unique or not rows.rgb_sha256.is_unique:
        raise ValueError("Expected one training record per independent image group")
    return rows, fingerprint


def silhouette(rgb, threshold):
    """Fill the largest external red-channel contour, removing all interior texture."""
    mask = (rgb[:, :, 0] > threshold).astype(np.uint8)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"No field of view at red threshold {threshold}")
    largest = max(contours, key=cv.contourArea)
    filled = cv.drawContours(np.zeros_like(mask), [largest], 0, 1, -1)
    return cv.boundingRect(largest), filled


def extract_features(train):
    outlines = {10: [], 25: [], 40: []}
    boxes = []
    # Reuse the training dataset's RGB conversion and per-file digest verification.
    for image, _ in RetinopathyDataset(train):
        rgb = np.asarray(image)
        for t, items in outlines.items():
            box, mask = silhouette(rgb, t)
            items.append(
                cv.resize(
                    mask.astype(np.float32), (8, 8), interpolation=cv.INTER_AREA
                ).ravel()
            )
            if t == 25:
                boxes.append(box)
    return {
        **{f"outline_{t}": np.array(items) for t, items in outlines.items()},
        "bounding_box": np.array(boxes),
        "width": np.array(boxes)[:, 2:3],
        "brightness_blur": train[["brightness", "blur_score"]].to_numpy(),
    }


def out_of_fold(features, target):
    if min(np.count_nonzero(target == k) for k in (0, 1)) < N_FOLDS:
        raise ValueError("Need at least five examples per class")
    folds = list(
        StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(
            features, target
        )
    )
    scores = cross_val_predict(
        RandomForestClassifier(**FOREST),
        features,
        target,
        cv=folds,
        method="predict_proba",
    )[:, 1]
    return scores, {
        "pooled_auroc": round(roc_auc_score(target, scores), 6),
        "fold_auroc": [round(roc_auc_score(target[i], scores[i]), 6) for _, i in folds],
    }


def bootstrap_interval(target, scores, draws=1000):
    """Stratified interval conditional on fixed out-of-fold predictions."""
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(target == k) for k in (0, 1)]
    estimates = []
    for _ in range(draws):
        idx = np.concatenate([rng.choice(s, len(s)) for s in strata])
        estimates.append(roc_auc_score(target[idx], scores[idx]))
    return np.quantile(estimates, [0.025, 0.975]).round(6).tolist()


def audit(train, fingerprint):
    features = extract_features(train)
    grades = train.diagnosis.to_numpy()
    target = (grades >= 2).astype(int)
    probes = {}
    for name, x in features.items():
        scores, metrics = out_of_fold(x, target)
        if name == "outline_25":
            metrics["fixed_score_bootstrap_95"] = bootstrap_interval(target, scores)
            for label, indices in {
                "grades_1_to_4": grades >= 1,
                "grades_1_and_2": np.isin(grades, [1, 2]),
            }.items():
                metrics[label] = {
                    "n": int(indices.sum()),
                    "auroc": round(roc_auc_score(target[indices], scores[indices]), 6),
                }
        probes[name] = metrics

    rng = np.random.default_rng(SEED)
    controls = [
        out_of_fold(features["outline_25"], rng.permutation(target))[1]["pooled_auroc"]
        for _ in range(10)
    ]
    widths = features["width"].ravel()
    counts = pd.crosstab(widths // 10 * 10, grades).reindex(
        columns=range(5), fill_value=0
    )
    return {
        "split_sha256": fingerprint,
        "partition": "train/primary",
        "n": len(train),
        "grade_at_least_2": int(target.sum()),
        "folds": N_FOLDS,
        "seed": SEED,
        "forest": FOREST,
        "opencv": cv.__version__,
        "sklearn": sklearn.__version__,
        "probes": probes,
        "outline_25_shuffled_auroc": controls,
        "width_bin_start_by_grade_0_to_4": {
            str(k): row.tolist() for k, row in counts.iterrows()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT_DIR / "frame_probe.json")
    args = parser.parse_args()
    cv.setNumThreads(1)
    train, fingerprint = training_rows(pd.read_csv(METADATA, dtype={"id_code": str}))
    result = audit(train, fingerprint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"{len(train)} training groups, outline AUROC {result['probes']['outline_25']['pooled_auroc']}"
    )


if __name__ == "__main__":
    main()
