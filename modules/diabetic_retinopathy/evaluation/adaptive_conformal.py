"""Label-blind local splits and delayed-feedback adaptive prediction sets."""

from collections import deque

import numpy as np

BUDGETS = (10, 25, 50, 100)
SEEDS = range(100, 130)
WINDOW = 50
DELAYS = (1, 10)


def partition(indices, seed):
    if (
        indices.ndim != 1
        or len(indices) <= max(BUDGETS)
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Need distinct calibration and evaluation images")
    order = np.random.default_rng(seed).permutation(indices)
    return order[: max(BUDGETS)], order[max(BUDGETS) :]


def rolling_sets(initial, scores, y, delay, adaptive):
    """Use outcomes only once their delay has elapsed. State resets on every call."""
    if (
        delay < 1
        or initial.shape != (WINDOW,)
        or scores.shape != (len(y), 5)
        or not np.isfinite(initial).all()
        or not np.isfinite(scores).all()
        or not np.isin(y, np.arange(5)).all()
    ):
        raise ValueError("Invalid prediction stream")
    buffer = deque(initial, maxlen=WINDOW)
    members = np.zeros_like(scores, dtype=bool)
    # Integer thousandths keep exact rank boundaries stable after many updates.
    alpha = 100
    for t, row in enumerate(scores):
        j = t - delay
        if j >= 0:
            buffer.append(scores[j, y[j]])
            if adaptive:
                alpha += 2 - 20 * int(not members[j, y[j]])
        rank = ((WINDOW + 1) * (1000 - alpha) + 999) // 1000
        if rank > WINDOW:
            members[t] = True
        elif rank > 0:
            members[t] = row <= sorted(buffer)[rank - 1]
    return members
