"""Compare policies using maxima of seed-averaged band costs at 20% capacity."""

import numpy as np

from modules.diabetic_retinopathy.evaluation import robust_metrics, shift_metrics
from modules.diabetic_retinopathy.training import dro_defer as d

BANDS = ("normal_cost", "intermediate_cost", "severe_cost")
METRICS = ("patient_cost", "overcall_rate", "severe_miss_rate", *BANDS, "worst")


def terms(y, pred):
    loss = d.risk.losses(y, pred)
    return np.column_stack([loss, loss[:, 0, None] * d.bands(y).T])


def denominator(y):
    return np.r_[len(y), (y < 3).sum(), (y >= 3).sum(), d.bands(y).sum(1)]


def estimate(inputs, indices):
    seeds = shift_metrics.estimate(inputs, indices)
    rates = seeds.mean(axis=1)
    return np.column_stack([rates, rates[:, 3:].max(axis=1)])


def paired(y, trials, draws=2000):
    if len(trials) != len(d.mv.SEEDS) or draws < 1:
        raise ValueError("Unmatched seeds or missing draws")
    candidate, prior, initial, change = (
        np.stack(block) for block in zip(*trials, strict=True)
    )
    if (
        candidate.shape != prior.shape
        or candidate.shape != (len(trials), len(y))
        or not np.isfinite(candidate).all()
        or not np.isfinite(prior).all()
        or initial.shape != change.shape
        or initial.shape != (*candidate.shape, 6)
    ):
        raise ValueError("Invalid paired inputs")
    norm = denominator(y)

    def difference(index):
        return estimate((candidate, initial, change, norm), index) - estimate(
            (prior, initial, change, norm), index
        )

    point = difference(np.arange(len(y))[None])[0]
    sampled = np.concatenate(
        [
            difference(index)
            for index in robust_metrics.resamples(y, draws, observed_only=True)
        ]
    )
    return {
        key: {
            "delta": float(point[i]),
            "ci95": np.quantile(sampled[:, i], [0.025, 0.975]).tolist(),
        }
        for i, key in enumerate(METRICS)
    }


def decision(paired, margin):
    checks = {
        "lower_worst": paired["worst"]["ci95"][1] < 0,
        "miss_limit": paired["severe_miss_rate"]["ci95"][1] <= margin,
        "mean_limit": paired["patient_cost"]["delta"] <= 0,
    }
    return {**checks, "passes": all(checks.values())}
