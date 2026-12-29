"""Patient-fold diagnostic probes of source identity among true grade-zero cases."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import patient_data as cohort
from modules.diabetic_retinopathy.evaluation import shift_images as frames
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import train_grl


def features(raw, y, images, field, keep):
    n = len(y)
    if images.ndim != 4 or images.shape[:2] != (n, 2) or images.shape[-1] != 66:
        raise ValueError("Expected ordered patient, eye and field measurements")
    fields = images.shape[2]
    if not 0 <= field < fields or keep.shape != (n,) or keep.dtype != bool:
        raise ValueError("Invalid field or patient mask")
    zero = (y.amax(1).numpy() == 0) & keep
    pair = images[zero, :, field]
    x = pair.mean(1)
    measurements = {
        "outline": x[:, :64],
        "intensity": x[:, 64:],
        "frame_and_intensity": x,
    }
    for k in data.ENCODERS:
        paired = raw[k].numpy().reshape(n, 2, fields, -1)
        measurements[k] = paired[zero, :, field].mean(1)
    summary = {
        "patients": int(zero.sum()),
        "empty_images": int((pair[:, :, :64].sum(-1) == 0).sum()),
    }
    for name, values in (
        ("area", x[:, :64].mean(1)),
        ("brightness", x[:, 64]),
        ("contrast", x[:, 65]),
    ):
        summary[name] = np.quantile(values, [0.25, 0.5, 0.75]).tolist()
    return measurements, summary


def probe(x, labels):
    if len(x) != len(labels) or np.bincount(labels, minlength=2).min() < 5:
        raise ValueError("Need five patient folds with both sites")
    auc = []
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(
        x, labels
    ):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1, class_weight="balanced", max_iter=2000),
        )
        model.fit(x[train], labels[train])
        auc.append(float(roc_auc_score(labels[test], model.decision_function(x[test]))))
    return {"folds": auc, "mean": float(np.mean(auc))}


def compare(source, target):
    report = {}
    for name, a in source.items():
        b = target[name]
        x = np.concatenate([a, b])
        labels = np.r_[np.zeros(len(a), dtype=int), np.ones(len(b), dtype=int)]
        shuffled = np.random.default_rng(42).permutation(labels)
        report[name] = {"site": probe(x, labels), "shuffled": probe(x, shuffled)}
    return report


def run():
    _, raw, y = data.validation()
    entry = cohort.load("eyepacs")
    stats, groups = {}, {}
    with np.load(frames.CACHE / "frames.npz", allow_pickle=False) as images:
        for field in (0, 1):
            name = f"field{field + 1}"
            groups[name], stats[name] = features(
                raw, y, images["source"], field, np.ones(len(y), dtype=bool)
            )
        strict = entry["strict"].numpy()
        for name, keep in (
            ("eyepacs", np.ones_like(strict)),
            ("eyepacs_strict", strict),
        ):
            groups[name], stats[name] = features(
                entry, entry["grades"], images["target"], 0, keep
            )
    probes = {
        name: {
            field: compare(groups[field], groups[name])
            for field in ("field1", "field2")
        }
        for name in ("eyepacs", "eyepacs_strict")
    }
    train_grl.save_result(
        "probes.json",
        {"threshold": frames.THRESHOLD, "quartiles": stats, "probes": probes},
        directory=frames.OUTPUT,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
