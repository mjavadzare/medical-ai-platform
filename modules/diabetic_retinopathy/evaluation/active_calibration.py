"""Pool-based query policies for five-grade LAC calibration."""

import numpy as np

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation.selective import entropy

BUDGETS = (10, 20, 25, 50)
GROUPS = 5


def diversity(p, budget):
    x = np.sqrt(p)
    distances = np.full(len(p), np.inf)
    i = int(entropy(p).argmax())
    chosen = []
    for _ in range(budget):
        chosen.append(i)
        distances = np.minimum(distances, np.sum((x - x[i]) ** 2, axis=1))
        distances[i] = -1
        i = int(distances.argmax())
    return np.array(chosen)


def strata(p):
    """Return indices in random pool order within each confidence quintile."""
    order = np.argsort(p.max(1), kind="stable")
    return np.sort(order.reshape(GROUPS, -1), axis=1)


def active_queries(p, queues, reveal, budget):
    """Only the callback can supply a grade, after its index has been chosen."""
    counts = np.zeros(GROUPS, dtype=int)
    groups, scores = [], []
    for step in range(budget):
        if step < GROUPS:
            h = step
        else:
            q = np.quantile(scores, 0.9, method="inverted_cdf")
            upper = np.bincount(
                np.asarray(groups)[np.asarray(scores) >= q], minlength=GROUPS
            )
            u = (upper + 0.1) / (counts + 1)
            gain = u * (1 - u) / (counts * (counts + 1))
            eligible = np.flatnonzero(counts < queues.shape[1])
            h = max(eligible, key=lambda j: (gain[j], -queues[j, counts[j]]))
        i = int(queues[h, counts[h]])
        y = reveal(i)
        if y not in range(5):
            raise ValueError("Invalid revealed grade")
        scores.append(1 - p[i, y])
        groups.append(h)
        counts[h] += 1
        yield i, y, h


def weighted_cut(scores, groups):
    counts = np.bincount(groups, minlength=GROUPS)
    if len(counts) != GROUPS or not counts.all() or len(scores) != len(groups):
        raise ValueError("Expected observations in all five groups")
    rank = (90 * (len(scores) + 1) + 99) // 100
    if rank > len(scores):
        return 1.0
    order = np.argsort(scores)
    mass = np.cumsum(1 / (GROUPS * counts[groups[order]]))
    # Include exact boundaries despite summation roundoff.
    i = np.searchsorted(mass, rank / len(scores) - 1e-12)
    return float(scores[order[i]])


def acquisitions(p, reveal):
    """Yield policy, label count, cutoff and severe yield at each prefix."""
    if len(p) != 100:
        raise ValueError("Expected the historical 100-image calibration pool")
    cp.scores(p)
    queues = strata(p)
    orders = {
        "random": np.arange(len(p)),
        "entropy": np.argsort(-entropy(p), kind="stable"),
        "diversity": diversity(p, max(BUDGETS)),
        "stratified": queues.T.ravel(),
    }
    for name, order in orders.items():
        labels = []
        for n in (*BUDGETS, 100) if name == "random" else BUDGETS:
            labels.extend(reveal(int(i)) for i in order[len(labels) : n])
            y = np.asarray(labels)
            scores = 1 - p[order[:n], y]
            yield name, n, cp.quantile(scores, 90), int((y >= 3).sum())

    history = []
    for item in active_queries(p, queues, reveal, max(BUDGETS)):
        history.append(item)
        n = len(history)
        if n in BUDGETS:
            ix, y, groups = np.asarray(history).T
            scores = 1 - p[ix, y]
            severe = int((y >= 3).sum())
            yield "active", n, weighted_cut(scores, groups), severe
            yield "unweighted", n, cp.quantile(scores, 90), severe
