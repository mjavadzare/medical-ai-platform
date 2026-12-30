"""Retrospective two-grader bounds. Labels are required for every oracle."""

from dataclasses import dataclass

import numpy as np

from modules.diabetic_retinopathy.evaluation import robust_metrics
from modules.diabetic_retinopathy.training import risk_defer as risk


@dataclass(frozen=True)
class Pair:
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray

    def __post_init__(self):
        if (
            self.y.ndim != 1
            or not len(self.y)
            or any(
                x.shape != self.y.shape
                or x.dtype.kind not in "iu"
                or x.min() < 0
                or x.max() > 4
                for x in (self.y, self.a, self.b)
            )
        ):
            raise ValueError("Expected aligned grades in 0 to 4")

    def costs(self):
        return risk.losses(self.y, self.a), risk.losses(self.y, self.b)

    def profile(self):
        y, a, b = self.y, self.a, self.b
        x, z = self.costs()
        gain = x[:, 0] - z[:, 0]
        wrong = (a != y) & (b != y)
        return {
            "patients": len(y),
            "both_correct": int(((a == y) & (b == y)).sum()),
            "atto_only": int(((a == y) & (b != y)).sum()),
            "dino_only": int(((a != y) & (b == y)).sum()),
            "same_wrong": int((wrong & (a == b)).sum()),
            "different_wrong": int((wrong & (a != b)).sum()),
            "shared_misses": int((x[:, 2] * z[:, 2]).sum()),
            "shared_overcalls": int((x[:, 1] * z[:, 1]).sum()),
            "rescuable": int((x[:, 2] > z[:, 2]).sum()),
            "at_risk": int((x[:, 2] < z[:, 2]).sum()),
            "overcalls_fixed": int((x[:, 1] > z[:, 1]).sum()),
            "overcalls_added": int((x[:, 1] < z[:, 1]).sum()),
            "beneficial": int((gain > 0).sum()),
            "neutral": int((gain == 0).sum()),
            "harmful": int((gain < 0).sum()),
            "both_wrong": int(wrong.sum()),
            "floor": float(np.minimum(x[:, 0], z[:, 0]).mean()),
            "atto_cost": float(x[:, 0].mean()),
            "dino_cost": float(z[:, 0].mean()),
            "free_error": float(wrong.mean()),
            "saturation": float((gain > 0).mean()),
        }

    def bounds(self, capacity):
        x, z = self.costs()
        gain = x[:, 0] - z[:, 0]
        sent = risk.refer(gain, capacity)
        k = int(sent.sum())
        # A single exchange of a lower gain for a higher gain improves cost.
        # Only patients tied at the cutoff can vary across optimal queues.
        cutoff = gain[sent].min()
        fixed = gain > cutoff
        slots = k - int(fixed.sum())
        change = z[:, 1] - x[:, 1]
        tied = np.sort(change[gain == cutoff])
        base = x[:, 1].sum() + change[fixed].sum()
        err_a = (self.a != self.y).astype(int)
        err_b = (self.b != self.y).astype(int)
        exact_gain = err_a - err_b
        final = np.where(sent[:, None], z, x)
        floor = np.minimum(x[:, 0], z[:, 0]).mean()
        optional = x[:, 0].mean() - gain[sent & (gain > 0)].sum() / len(gain)
        return {
            "budget": k,
            "oracle_cost": float(final[:, 0].mean()),
            "oracle_error": float(np.where(sent, err_b, err_a).mean()),
            "oracle_misses": int(final[:, 2].sum()),
            "oracle_overcalls": int(final[:, 1].sum()),
            "min_overcalls": int(base + tied[:slots].sum()),
            "max_overcalls": int(base + tied[-slots:].sum()),
            "min_error": float(
                np.where(risk.refer(exact_gain, capacity), err_b, err_a).mean()
            ),
            "optional_cost": float(optional),
            "capacity_loss": float(np.maximum(gain[~sent], 0).sum() / len(gain)),
            "forced_loss": float(np.maximum(-gain[sent], 0).sum() / len(gain)),
            "floor": float(floor),
        }

    def queue(self, weights):
        if (
            weights.shape != self.y.shape
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or (weights > 1).any()
        ):
            raise ValueError("Expected referral probabilities")
        x, z = self.costs()
        gain, over, miss = (x - z).T
        return {
            "helped": float(weights[gain > 0].sum()),
            "neutral": float(weights[gain == 0].sum()),
            "harmed": float(weights[gain < 0].sum()),
            "rescued": float(weights[miss > 0].sum()),
            "new_misses": float(weights[miss < 0].sum()),
            "removed_overcalls": float(weights[over > 0].sum()),
            "new_overcalls": float(weights[over < 0].sum()),
            "saved_units": float(weights @ np.maximum(gain, 0)),
            "added_units": float(weights @ np.maximum(-gain, 0)),
            "cost": float((x[:, 0] - weights * gain).mean()),
        }


def decompose(atto, policy, oracle, floor):
    if (
        not np.isfinite([atto, policy, oracle, floor]).all()
        or min(oracle - floor, policy - oracle, floor, atto - floor) < -1e-12
    ):
        raise ValueError("Invalid cost ordering")
    return {
        "floor": floor,
        "workload": oracle - floor,
        "gap": policy - oracle,
        "floor_share": floor / policy if policy else None,
        "gap_share": (policy - oracle) / policy if policy else None,
        "capture": (atto - policy) / (atto - oracle) if atto > oracle else None,
    }


def bootstrap(y, trials, draws=2000):
    """Resample once across seeds and recompute both 20% allocations in each draw."""
    if len(trials) != len(risk.mv.SEEDS) or draws < 1:
        raise ValueError("Expected matched seeds and positive draws")
    scores, initial, backup = (np.stack(items) for items in zip(*trials, strict=True))
    if any(
        t.shape != (len(trials), len(y)) or not np.isfinite(t).all()
        for t in (scores, initial, backup)
    ):
        raise ValueError("Unmatched patient trials")
    n = len(y)
    k = risk.budget(n, 20)
    gains = initial - backup
    minimum = np.minimum(initial, backup)

    def estimate(ix):
        # Stable ranks preserve the original order among ties in repeated rows.
        order = np.argsort(scores[:, ix], axis=-1, kind="stable")[:, :, -k:]
        values = gains[:, ix]
        actual = np.take_along_axis(values, order, axis=2).sum(2)
        optimal = np.partition(values, n - k, axis=2)[:, :, -k:].sum(2)
        gap = (optimal - actual).mean(0) / n
        floor = minimum[:, ix].mean((0, 2))
        return np.column_stack([gap, floor])

    point = estimate(np.arange(n)[None])[0]
    samples = np.concatenate(
        [estimate(ix) for ix in robust_metrics.resamples(y, draws, observed_only=True)]
    )
    return {
        name: {
            "estimate": float(point[i]),
            "ci95": np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
        }
        for i, name in enumerate(("gap", "floor"))
    }
