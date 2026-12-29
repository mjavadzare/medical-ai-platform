"""Rebuild screened image order and summarize frame and intensity without labels."""

import hashlib

import cv2 as cv
import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import deepdrid, frame_probe
from modules.diabetic_retinopathy.evaluation import patient_data as cohort
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof

OUTPUT = cohort.OUTPUT.parent / "domain_failure"
CACHE = cohort.CACHE.parent / "domain_failure"
THRESHOLD = 25


def describe(rgb):
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a resized RGB frame")
    if rgb[:, :, 0].max() <= THRESHOLD:
        # No detectable field. Keep the patient, coding both moments as zero.
        return np.zeros(66)
    _, mask = frame_probe.silhouette(rgb, THRESHOLD)
    outline = cv.resize(mask.astype(np.float32), (8, 8), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)[mask.astype(bool)]
    return np.r_[outline.ravel(), gray.mean(), gray.std()]


def source_images():
    audit, _, y = data.validation()
    digest = hashlib.sha256()
    rows = []
    for name, _, _, _, blob in deepdrid.source.manifest():
        image = np.asarray(data.read(deepdrid.source.LOCAL / (name + ".jpg"), blob))
        digest.update(image.tobytes())
        rows.append(image)
    if digest.hexdigest() != audit["images_sha256"] or len(rows) != 4 * len(y):
        raise ValueError("Changed development frames")
    return np.stack(rows)


def source():
    return np.stack([describe(image) for image in source_images()]).reshape(
        -1, 2, 2, 66
    )


def target():
    entry = cohort.load("eyepacs")
    meta = oof.study.read(cohort.OUTPUT / "audit.json")["cohorts"]["eyepacs"]
    print("Rechecking prior retinal sources", flush=True)
    refs = cohort.references()
    print("Rebuilding the EyePACS screen", flush=True)
    report, strict, y, images = cohort.cohort("eyepacs", refs)
    if (
        report != {k: v for k, v in meta.items() if k != "hashes"}
        or not torch.equal(strict, entry["strict"])
        or not torch.equal(y, entry["grades"])
    ):
        raise ValueError("Changed screening or order")
    return np.stack([describe(rgb) for rgb in images]).reshape(len(y), 2, 1, 66)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    dev = source()
    external = target()
    print("Measured", dev.shape, external.shape, flush=True)
    np.savez(CACHE / "frames.npz", source=dev, target=external)


if __name__ == "__main__":
    prepare()
