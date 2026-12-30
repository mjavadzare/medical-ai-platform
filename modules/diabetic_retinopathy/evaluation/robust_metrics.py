"""Paired patient uncertainty with reranking and grade-specific denominators."""

import numpy as np

from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.evaluation import shift_metrics as shift

KEYS = (*shift.MEASURES, "severe_miss_rate", "overcall_rate")


def inputs(samples, y):
    scores, base, gain, norm = shift.trial(samples, y)
    severe = (y >= 3).sum()
    if not 0 < severe < len(y) or not norm[0]:
        raise ValueError("Need severe and grade-zero patients")
    cols = [hm.OUTCOMES.index(k) for k in ("patient_misses", "patient_overcalls")]
    a, b = [np.stack([row[j][:, cols] for row in samples]) for j in (1, 2)]
    return (
        scores,
        np.concatenate((base, a), axis=2),
        np.concatenate((gain, b - a), axis=2),
        np.r_[norm, severe, len(y) - severe],
    )


def resamples(y, draws, *, observed_only=False):
    rng = np.random.default_rng(42)
    for offset in range(0, draws, 32):
        yield shift.strata(y, rng, min(32, draws - offset), observed_only=observed_only)


def paired(trials, y, candidate, draws=2000, *, observed_only=False):
    if candidate not in trials or len(trials) < 2 or draws < 1:
        raise ValueError("Need paired trials and resamples")
    methods = {name: inputs(samples, y) for name, samples in trials.items()}
    ix = np.arange(len(y))[None]
    estimates = {k: shift.estimate(v, ix)[0] for k, v in methods.items()}
    chunks = {k: [] for k in methods}
    for index in resamples(y, draws, observed_only=observed_only):
        for k, trial in methods.items():
            chunks[k].append(shift.estimate(trial, index).mean(1))
    intervals = {}
    for k in methods:
        if k == candidate:
            continue
        point = estimates[candidate] - estimates[k]
        diff = np.concatenate(chunks[candidate]) - np.concatenate(chunks[k])
        intervals[k] = {
            key: {
                "delta": float(point[:, i].mean()),
                "per_seed": point[:, i].tolist(),
                "ci95": np.quantile(diff[:, i], [0.025, 0.975]).tolist(),
                "draws": len(diff),
            }
            for i, key in enumerate(KEYS)
        }
    return intervals
