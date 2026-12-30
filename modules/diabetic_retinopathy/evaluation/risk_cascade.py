"""Whole-patient selective grading with an exactly matched specialist queue."""

from dataclasses import dataclass

import numpy as np

from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import robust_metrics, shift_metrics
from modules.diabetic_retinopathy.training import risk_defer as risk

CAPACITY = 20
ENDPOINTS = (
    "patient_cost",
    "zero_recall",
    "false_zero",
    "severe_miss_rate",
    "severe_to_zero",
)


@dataclass(frozen=True)
class Route:
    exits: np.ndarray
    sent: np.ndarray

    def __post_init__(self):
        if (
            self.exits.shape != self.sent.shape
            or self.sent.ndim != 1
            or self.exits.dtype != bool
            or self.sent.dtype != bool
            or (self.exits & self.sent).any()
            or self.sent.sum() != risk.budget(len(self.sent), CAPACITY)
        ):
            raise ValueError("Inconsistent exit and referral masks")

    def complete(self, student, specialist):
        """Only the referred subset requires specialist predictions."""
        if student.shape != self.sent.shape or specialist.shape != (
            int(self.sent.sum()),
        ):
            raise ValueError("Missing or extra grader decisions")
        if any(
            a.dtype.kind not in "iu" or not np.isin(a, range(5)).all()
            for a in (student, specialist)
        ):
            raise ValueError("Invalid patient grades")
        result = student.copy()
        result[self.exits] = 0
        result[self.sent] = specialist
        return result


def route(candidate, student, priority, *, mode="protected", fold=None):
    """Route using Atto information only for an Atto gate, without test labels."""
    if (
        candidate.shape != priority.shape
        or student.shape != candidate.shape
        or candidate.dtype != bool
        or student.dtype.kind not in "iu"
        or not np.isin(student, range(5)).all()
    ):
        raise ValueError("Invalid gate or student")
    original = risk.refer(priority, CAPACITY)
    if mode == "protected":
        return Route(candidate & (student < 3) & ~original, original)
    if (
        mode not in ("early", "veto")
        or fold is None
        or fold.shape != candidate.shape
        or fold.dtype.kind not in "iu"
    ):
        raise ValueError("Need a refill policy and patient folds")
    exits = candidate.copy()
    if mode == "veto":
        exits &= student < 3
    sent = np.zeros_like(exits)
    for k in np.unique(fold):
        ids = np.flatnonzero(fold == k)
        quota = int(original[ids].sum())
        if not quota:
            continue
        ranked = ids[np.argsort(priority[ids], kind="stable")]
        pending = ranked[~exits[ranked]]
        shortage = quota - len(pending)
        if shortage > 0:
            cancel = ranked[exits[ranked]][-shortage:]
            exits[cancel] = False
            sent[cancel] = True
        sent[pending[-quota:]] = True
    return Route(exits, sent)


def differences(y, student, frequency):
    """Nonreferred changes averaged across fixed gates. Referrals cancel these changes."""
    active = frequency * ((student == 1) | (student == 2))
    return active[:, None] * np.column_stack(
        (
            (student == y).astype(float) - (y == 0),
            y == 0,
            y > 0,
            np.zeros(len(y)),
            y >= 3,
        )
    )


def paired(y, students, priorities, gates, draws=2000):
    gz.validate(y)
    if (
        gates.dtype != bool
        or gates.ndim != 2
        or gates.shape[1] != len(y)
        or len(gates) == 0
    ):
        raise ValueError("Need aligned patient gate masks")
    freq = gates.mean(0)
    base = np.stack([differences(y, a, freq) for a in students])
    if priorities.shape != base.shape[:2] or not np.isfinite(priorities).all():
        raise ValueError("Unmatched referral priorities")
    high = (y >= 3).sum()
    norm = np.array([len(y), (y == 0).sum(), (y > 0).sum(), high, high])
    inputs = (priorities, base, -base, norm)
    point = shift_metrics.estimate(inputs, np.arange(len(y))[None])[0].mean(0)
    boot = np.concatenate(
        [
            shift_metrics.estimate(inputs, ix).mean(1)
            for ix in robust_metrics.resamples(y, draws, observed_only=True)
        ]
    )
    return {
        k: {
            "delta": float(point[i]),
            "ci95": np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
        }
        for i, k in enumerate(ENDPOINTS)
    }


def checks(pairs):
    results = {
        "lower_cost": pairs["patient_cost"]["ci95"][1] < 0,
        "higher_recall": pairs["zero_recall"]["ci95"][0] > 0,
        "false_zero_limit": pairs["false_zero"]["ci95"][1] <= gz.LIMIT,
        "miss_limit": pairs["severe_miss_rate"]["ci95"][1] <= 0,
        "severe_zero_limit": pairs["severe_to_zero"]["ci95"][1] <= 0,
    }
    return {**results, "passes": all(results.values())}
