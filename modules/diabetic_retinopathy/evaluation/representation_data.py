"""Align frozen bilateral features and check historical samples before probing."""

from dataclasses import dataclass

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as prev
from modules.diabetic_retinopathy.evaluation import grade_zero_source
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof

OUTPUT = grade_zero_source.OUTPUT.parent / "representation"
ENCODERS = data.ENCODERS
SITES = tuple(prev.SOURCES)


@dataclass(frozen=True)
class Cohort:
    y: np.ndarray
    x: dict

    def __post_init__(self):
        if (
            self.y.ndim != 1
            or self.y.dtype.kind not in "iu"
            or not np.isin(self.y, range(5)).all()
            or set(self.x) != set(ENCODERS)
            or any(
                v.ndim != 2 or len(v) != len(self.y) or not np.isfinite(v).all()
                for v in self.x.values()
            )
        ):
            raise ValueError("Incomplete patient features")


def bilateral(features, n, fields):
    x = features.double().numpy()
    if fields not in (1, 2) or x.ndim != 2 or len(x) != n * 2 * fields:
        raise ValueError("Expected complete eyes and fields")
    return x.reshape(n, 2, fields, -1).mean(1)


def split_fields(y, features):
    return [
        Cohort(y, {name: x[:, f] for name, x in features.items()}) for f in range(2)
    ]


def load_source():
    audit, validation, vy = data.validation()
    training = {}
    labels = []
    for name in ENCODERS:
        record, x, y = data.load(name)
        if record["key"]["reference"] != audit["key"]:
            raise ValueError("Changed source validation")
        training[name] = bilateral(x.flatten(0, 2), len(y), 2)
        labels.append(y.amax(1).numpy())
    np.testing.assert_array_equal(*labels)
    val = {name: bilateral(validation[name], len(vy), 2) for name in ENCODERS}
    source = split_fields(labels[0], training)
    held = split_fields(vy.amax(1).numpy(), val)
    return source, held


def load():
    source, held = load_source()
    prior = oof.study.read(grade_zero_source.OUTPUT / "comparison.json")["sites"]
    targets = {}
    for site, loader in prev.SOURCES.items():
        entry = loader()
        for key, mask in [
            (site, torch.ones_like(entry["strict"])),
            (site + "_strict", entry["strict"]),
        ]:
            raw, grades = prev.prior.external.subset(entry, 1, mask)
            y = grades.amax(1).numpy()
            if np.bincount(y, minlength=5).tolist() != prior[key]["counts"]:
                raise ValueError("Changed external cohort")
            targets[key] = Cohort(
                y, {name: bilateral(v, len(y), 1)[:, 0] for name, v in raw.items()}
            )
    return source, held, targets
