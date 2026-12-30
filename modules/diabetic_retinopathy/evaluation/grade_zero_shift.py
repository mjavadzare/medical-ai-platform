"""Hold validation patients fixed for image stress and use source-only feature axes."""

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_domain_failure as fields
from modules.diabetic_retinopathy.evaluation import compare_dro_defer as prev
from modules.diabetic_retinopathy.evaluation import compare_grade_zero as audit
from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import grade_zero_source as source
from modules.diabetic_retinopathy.evaluation import (
    patient_frozen,
    robust_stress,
    shift_images,
)
from modules.diabetic_retinopathy.training import encoder_specific, oof, risk_kd
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result


class Axis:
    def __init__(self, x, y):
        if len(y) != len(x) or not (y == 0).any() or not (y > 0).any():
            raise ValueError("Missing source class")
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        self.zero = z[y == 0].mean(0)
        self.direction = self.zero - z[y > 0].mean(0)
        self.distance = np.linalg.norm(self.direction)
        if self.distance < 1e-12:
            raise ValueError("Indistinguishable centroids")

    def measure(self, x, y):
        gz.validate(y)
        z = self.scaler.transform(x)
        delta = z[y == 0].mean(0) - self.zero
        return {
            "axis_auc": float(roc_auc_score(y == 0, z @ self.direction)),
            "zero_shift": float(np.linalg.norm(delta) / self.distance),
            "toward_nonzero": float(-delta @ self.direction / self.distance**2),
        }


def train_axes():
    axes = {}
    for name in data.ENCODERS:
        _, raw, labels = data.load(name)
        x = raw.double().mean(1).numpy()
        y = labels.amax(1).numpy()
        for f in range(2):
            axes[name, f] = Axis(x[:, f], y)
    return axes


def measure(raw, y, axes, f):
    return {
        name: axes[name, f].measure(
            raw[name].double().reshape(len(y), 2, -1).mean(1).numpy(), y
        )
        for name in data.ENCODERS
    }


def predictions(raw, y, models, args):
    inputs = {k: patient_frozen.expand(x, 1) for k, x in raw.items()}
    results = defaultdict(list)
    for seed in mv.SEEDS:
        a, b = prev.grading.predict(inputs, models, None, prev.PRIMARY, seed)
        sent = gz.risk.refer(source.score(a, seed, *args), 20)
        for name, mask in (
            ("atto", np.zeros(len(y), bool)),
            ("dino", np.ones(len(y), bool)),
            ("constrained", sent),
        ):
            results[name].append(audit.diagnostics(y, a, b, mask))
    return {k: gz.average(rows) for k, rows in results.items()}


@torch.no_grad()
def evaluate():
    models = risk_kd.load()
    teachers = encoder_specific.load()
    for seed in mv.SEEDS:
        models[prev.PRIMARY, seed, "dinov3"] = teachers["filter", seed, "dinov3"]
    args = source.setup()
    axes = train_axes()
    previous = oof.study.read(shift_images.OUTPUT / "stress.json")
    _, original, grades = data.validation()
    y = grades.amax(1).numpy()
    clean = {k: original[k] for k in data.ENCODERS}
    robust_stress.verify(clean, previous["variants"]["original"]["hashes"], 4 * len(y))
    validation = {}
    for variant in ("original", *robust_stress.KINDS):
        raw = (
            clean
            if variant == "original"
            else robust_stress.load(variant, previous, 4 * len(y))
        )
        block = {}
        for f in range(2):
            selected = {k: fields.select(v, (f, f)) for k, v in raw.items()}
            block[str(f + 1)] = {
                "axis": measure(selected, y, axes, f),
                "methods": predictions(selected, y, models, args),
            }
        validation[variant] = block
        print(variant, flush=True)
    external = {}
    for name, loader in prev.SOURCES.items():
        entry = loader()
        for site, mask in (
            (name, torch.ones_like(entry["strict"])),
            (name + "_strict", entry["strict"]),
        ):
            raw, labels = prev.prior.external.subset(entry, 1, mask)
            external[site] = {
                str(f + 1): measure(raw, labels.amax(1).numpy(), axes, f)
                for f in range(2)
            }
    save_result(
        "shift.json",
        {
            "source_counts": np.bincount(y, minlength=5).tolist(),
            "validation": validation,
            "external": external,
        },
        directory=source.OUTPUT,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
