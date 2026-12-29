"""Post hoc sensitivity of frozen grades to synthetic source image changes."""

import csv

import cv2 as cv
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_failure as study
from modules.diabetic_retinopathy.evaluation import ood_data
from modules.diabetic_retinopathy.evaluation import shift_images as frames
from modules.diabetic_retinopathy.training.train_grl import save_result

SIZE = 188
CONTRAST = 0.75
VARIANTS = ("original", "shrink", "resample", "contrast", "combined")


def transform(rgb, kind):
    if kind not in VARIANTS or rgb.shape != (224, 224, 3):
        raise ValueError("Invalid stress test input")
    if kind in ("contrast", "combined"):
        _, mask = frames.frame_probe.silhouette(rgb, frames.THRESHOLD)
        inside = mask.astype(bool)
        values = rgb[inside]
        rgb = rgb.copy()
        rgb[inside] = np.rint(
            CONTRAST * values + (1 - CONTRAST) * values.mean(0)
        ).astype(np.uint8)
    if kind in ("shrink", "resample", "combined"):
        small = cv.resize(rgb, (SIZE, SIZE), interpolation=cv.INTER_AREA)
        if kind == "resample":
            return cv.resize(small, (224, 224), interpolation=cv.INTER_LINEAR)
        pad = (224 - SIZE) // 2
        return np.pad(small, ((pad, pad), (pad, pad), (0, 0)))
    return rgb


def evaluate():
    prior = study.oof.study.read(frames.OUTPUT / "comparison.json")["cohorts"]
    _, cached, y = study.data.validation()
    images = frames.source_images()
    torch.set_num_threads(4)
    encoders = {name: ood_data.ff.Encoder(name) for name in study.data.ENCODERS}
    reports = {}
    runs = []
    for kind in VARIANTS:
        batch = np.stack([transform(image, kind) for image in images])
        raw = {}
        for name, model in encoders.items():
            print(kind, name, flush=True)
            raw[name] = ood_data.encode(model, batch, name)
            if kind == "original":
                torch.testing.assert_close(raw[name], cached[name], atol=0, rtol=0)
        hashes = {name: study.oof.digest(values) for name, values in raw.items()}
        reports[kind] = {"hashes": hashes}
        torch.set_num_threads(1)
        for field in ("field1", "field2"):
            selected = {k: study.select(v, study.VIEWS[field]) for k, v in raw.items()}
            rows, _, matrix = study.score(selected, y, 1)
            means = study.old.prior.base.summarize(rows)
            if kind == "original" and (
                means != prior[field]["means"] or matrix != prior[field]["confusion"]
            ):
                raise ValueError("Changed source outcomes")
            reports[kind][field] = means
            runs.extend({"variant": kind, "field": field, **r} for r in rows)
        torch.set_num_threads(4)
    save_result(
        "stress.json",
        {"size": SIZE, "contrast": CONTRAST, "variants": reports},
        directory=frames.OUTPUT,
    )
    with (frames.OUTPUT / "stress.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
