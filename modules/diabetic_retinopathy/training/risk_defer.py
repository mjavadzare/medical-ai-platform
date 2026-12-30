"""Price the predicted effect of DINOv3 referral on two conditional risks."""

import json
from itertools import product

import numpy as np
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import patient_frozen
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import risk_defer_oof as source
from modules.diabetic_retinopathy.training.train_grl import save_result

CAPACITIES = (10, 20, 30, 40)
GRID = (0, 0.25, 0.5, 1, 2, 4, 8, 16, 32)
KEYS = ("cost", "overcall", "miss")
CONFIG = {
    "capacities": list(CAPACITIES),
    "grid": list(GRID),
    "alpha": dr.ALPHA,
    "min_overcall_drop": 0.01,
    "features": "full",
    "seeds": list(mv.SEEDS),
}


def budget(n, capacity):
    if capacity not in CAPACITIES or n < 2:
        raise ValueError("Invalid referral budget")
    return (n * capacity + 99) // 100


def refer(scores, capacity):
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores")
    sent = np.zeros(len(scores), dtype=bool)
    sent[np.argsort(scores, kind="stable")[-budget(len(scores), capacity) :]] = True
    return sent


def losses(y, pred):
    high = y >= 3
    miss = high & (pred < 3)
    return np.column_stack(
        ((y != pred) + 4 * miss, (~high) & (pred >= 3), miss)
    ).astype(float)


def components(eyes, p, models):
    x = dr.features(eyes, p)["full"]
    return np.column_stack([dr.predict(x, models[k]) for k in KEYS])


def score(parts, weights):
    a, b = weights
    return parts[:, 0] + a * parts[:, 1] + b * parts[:, 2]


def objective(rates, baseline, weights):
    a, b = weights
    violation = max(0.0, rates[1] - baseline[1] + CONFIG["min_overcall_drop"]) + max(
        0.0, rates[2] - baseline[2]
    )
    return (round(float(violation), 12), float(rates[0]), a + b, a)


def optimize(trials, y, capacity):
    n = len(y)
    norm = np.array([n, (y < 3).sum(), (y >= 3).sum()]) * len(trials)
    if not norm.all():
        raise ValueError("Both severity groups required")

    def rates(weights):
        totals = np.zeros(3)
        for initial, reduction, parts, old in trials:
            queue = old if weights is None else score(parts, weights)
            totals += initial.sum(0) - reduction[refer(queue, capacity)].sum(0)
        return totals / norm

    baseline = rates(None)
    values = []
    for pair in product(GRID, repeat=2):
        actual = rates(pair)
        values.append((objective(actual, baseline, pair), pair, actual))
    key, weights, result = min(values, key=lambda v: v[0])
    return {
        "weights": list(weights),
        "feasible_pairs": sum(row[0][0] == 0 for row in values),
        "shortfall": key[0],
        "patient": baseline.tolist(),
        "unconstrained": values[0][2].tolist(),
        "selected": result.tolist(),
    }


def train_student(y, students, teachers, routers):
    trials = []
    models = {}
    for j, seed in enumerate(mv.SEEDS):
        x, delta, fields = [], [], []
        for f in range(2):
            eyes, p = students[j, :, f, :2], students[j, :, f, 2]
            features = dr.features(eyes, p)
            initial = losses(y, p.argmax(1))
            change = initial - losses(y, teachers[j, :, f, 2].argmax(1))
            old = dr.predict(
                features["patient"], routers[str(seed)]["models"]["patient"]
            )
            x.append(features["full"])
            delta.append(change)
            fields.append((initial, change, eyes, p, old))
        inputs = np.vstack(x)
        targets = np.vstack(delta)
        fitted = {k: dr.fit(inputs, targets[:, i]) for i, k in enumerate(KEYS)}
        models[str(seed)] = fitted
        for initial, change, eyes, p, old in fields:
            trials.append((initial, change, components(eyes, p, fitted), old))
    return {
        "models": models,
        "budgets": {str(c): optimize(trials, y, c) for c in CAPACITIES},
    }


def train():
    report, y, outputs = source.load()
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    results = {
        arm: train_student(y.max(1), outputs[arm], outputs["dino"], routers)
        for arm in source.STUDENTS
    }
    save_result(
        "routers.json",
        {"config": CONFIG, "source": report, "students": results},
        directory=source.OUTPUT,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        train()
