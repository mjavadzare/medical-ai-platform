"""Fit an empirical Pareto rule for protected grade-zero actions."""

from itertools import product

import numpy as np
from scipy.special import xlogy

from modules.diabetic_retinopathy.evaluation import risk_adaptation as ranks

COST = np.array(
    [
        [0, 1, 2, 3, 4],
        [1, 0, 1, 2, 3],
        [3, 1, 0, 1, 2],
        [12, 7, 5, 0, 1],
        [16, 10, 7, 2, 0],
    ],
    dtype=float,
)
PERCENTILES = (10, 25, 50, 75)
GRID = tuple(product(("agreement", "projected"), (1, 2), range(len(PERCENTILES) + 1)))
POLICIES = (
    "reference",
    *(f"{gate}_g{grade}_{(*PERCENTILES, 'all')[i]}" for gate, grade, i in GRID),
)
VARIANTS = ("selected", "no_veto", "no_severe_guard", "old_loss")


def loss(scale):
    matrix = COST.copy()
    matrix[3:, 0] = matrix[3:, 1] + scale * (matrix[3:, 0] - matrix[3:, 1])
    return matrix


def rank_masks(grades, source, projected):
    """Use leave-one-out ranks for the calibration prefix and full ranks thereafter."""
    n = len(grades)
    if source.shape != projected.shape or source.ndim != 1 or not 0 < n < len(source):
        raise ValueError("Need aligned calibration and test scores")

    def calls(score):
        if not np.isfinite(score).all():
            raise ValueError("Invalid scores")
        nonzero = grades > 0
        full = ranks.cutoff(score[:n][nonzero])
        mask = score > full
        # For calibration row i only its comparison against its own cutoff matters.
        # Count all other nonzero scores >= score[i] for conservative ties.
        count = (score[:n, None] <= score[:n][nonzero]).sum(1) - nonzero.astype(int)
        size = int(nonzero.sum()) - nonzero.astype(int)
        mask[:n] = count < (size + 1) // 10
        return mask

    p = calls(projected)
    return {"projected": p, "agreement": p & calls(source)}


def entropy(p):
    if (
        p.ndim != 2
        or p.shape[1] != 5
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("Need five probabilities per patient")
    return -xlogy(p, p).sum(1) / np.log(5)


def veto_grid(fit, query, masks):
    """Freeze cutoffs using only the fitting patients."""
    allowed = entropy(query) <= np.percentile(entropy(fit), 75)
    limits = np.r_[np.percentile(fit[:, 3:].sum(1), PERCENTILES), np.inf]
    student = query.argmax(1)
    high = query[:, 3:].sum(1)
    options = np.stack(
        [
            np.zeros(len(query), bool),
            *[
                masks[head] & (student >= 1) & (student <= grade) & (high <= limits[i])
                for head, grade, i in GRID
            ],
        ]
    )
    return options, allowed


def pareto(values):
    """Minimize all columns. Exact ties stay on the same frontier."""
    a, b = values[:, None, :], values[None, :, :]
    return ~((a <= b).all(2) & (a < b).any(2)).any(0)


def select(grades, student, actions, *, severe_guard=True, historical=False):
    if (
        actions.shape[1:] != grades.shape
        or actions.dtype != bool
        or actions[0].any()
        or student.shape != grades.shape
        or not np.isin(grades, range(5)).all()
        or not np.isin(student, range(5)).all()
        or (actions & ~np.isin(student, [1, 2])).any()
    ):
        raise ValueError("Invalid calibration actions or missing reference")
    false = actions[:, grades > 0].sum(1)
    rescue = actions[:, grades == 0].sum(1)
    feasible = false * 50 <= (grades > 0).sum()
    if severe_guard:
        feasible &= ~actions[:, grades >= 3].any(1)
        if not (grades >= 3).any():
            feasible[1:] = False
    ids = np.flatnonzero(feasible)
    delta = (
        COST[grades, 0] - COST[grades, student]
        if not historical
        else (student == grades).astype(float) - (grades == 0)
    )
    values = np.column_stack((actions @ delta, false, -rescue))
    front = ids[pareto(values[ids])]
    chosen = min(front, key=lambda i: tuple(values[i]))
    return int(chosen), len(ids), len(front)


def learn(grades, fit_p, query_p, masks):
    """Only the calibration prefix has labels. Return masks for held-out rows."""
    n = len(grades)
    options, allowed = veto_grid(fit_p, query_p, masks)
    guarded = options & allowed
    student = query_p[:n].argmax(1)
    out = {k: v[n:] for k, v in masks.items()}
    out["entropy"] = out["agreement"] & allowed[n:]
    audit = {}
    for name in VARIANTS:
        grid = options if name == "no_veto" else guarded
        choice, feasible, front = select(
            grades,
            student,
            grid[:, :n],
            severe_guard=name != "no_severe_guard",
            historical=name == "old_loss",
        )
        out[name] = grid[choice, n:]
        audit[name] = (POLICIES[choice], feasible, front)
    return out, audit
