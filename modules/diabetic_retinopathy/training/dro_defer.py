"""Select a fixed-budget referral rule under worst field-by-grade mixtures."""

import hashlib
import json
from itertools import product

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import patient_frozen
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import (
    oof,
)
from modules.diabetic_retinopathy.training import (
    risk_defer as risk,
)
from modules.diabetic_retinopathy.training import (
    risk_defer_oof as source,
)
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = source.OUTPUT.parent / "dro_defer"
GRID = sorted(
    {(a / c, b / c) for a, b, c in product(risk.GRID, risk.GRID, (0.5, 1, 2))}
)
CONFIG = {
    "grid": [list(pair) for pair in GRID],
    "bands": [[0], [1, 2], [3, 4]],
    "fields": 2,
    "prior": risk.CONFIG,
}


def bands(y):
    groups = np.array([np.isin(y, levels) for levels in CONFIG["bands"]])
    if y.ndim != 1 or not groups.any(1).all() or not groups.any(0).all():
        raise ValueError("Need valid grades and all three bands")
    return groups


def trials(y, student, teacher, models, routers):
    for j, seed in enumerate(mv.SEEDS):
        for f in range(2):
            eyes, p = student[j, :, f, :2], student[j, :, f, 2]
            initial = risk.losses(y, p.argmax(1))
            gain = initial - risk.losses(y, teacher[j, :, f, 2].argmax(1))
            parts = risk.components(eyes, p, models[str(seed)])
            old = dr.predict(
                dr.features(eyes, p)["patient"], routers[str(seed)]["models"]["patient"]
            )
            yield initial, gain, parts, old


def select(y, samples, cap, previous):
    groups = bands(y)
    if len(samples) != 2 * len(mv.SEEDS):
        raise ValueError("Missing field or seed")
    norm = np.array([len(y), (y < 3).sum(), (y >= 3).sum()]) * len(samples)

    def evaluate(pair):
        final = []
        for initial, gain, parts, old in samples:
            queue = old if pair is None else risk.score(parts, pair)
            final.append(initial - gain * risk.refer(queue, cap)[:, None])
        outcomes = np.stack(final)
        rates = outcomes.sum((0, 1)) / norm
        # Seed-major order with two field simulations per seed. Never combine queues.
        by_field = outcomes[:, :, 0].reshape(-1, 2, len(y)).mean(0)
        costs = by_field @ groups.T / groups.sum(1)
        return {
            "weights": None if pair is None else list(pair),
            "rates": rates.tolist(),
            "field_costs": costs.tolist(),
            "worst": float(costs.max()),
        }

    patient = evaluate(None)
    rows = [evaluate(pair) for pair in GRID]
    prior = next(r for r in rows if r["weights"] == previous["weights"])
    if (
        patient["rates"] != previous["patient"]
        or prior["rates"] != previous["selected"]
    ):
        raise ValueError("Source replay mismatch")

    def key(r):
        return risk.objective(r["rates"], patient["rates"], r["weights"])

    def robust(r):
        violation, *rest = key(r)
        return (violation, r["worst"], *rest)

    best = min(rows, key=robust)
    return {
        "feasible_pairs": sum(key(r)[0] == 0 for r in rows),
        "shortfall": key(best)[0],
        "patient": patient,
        "constrained": prior,
        "mean_grid": min(rows, key=key),
        "dro": best,
    }


def fingerprint():
    return hashlib.sha256(
        (source.OUTPUT / "routers.json").read_text(encoding="utf8").encode()
    ).hexdigest()


def train():
    meta, grades, outputs = source.load()
    y = grades.max(1)
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    prior = oof.study.read(source.OUTPUT / "routers.json")
    if prior["source"] != meta or prior["config"] != risk.CONFIG:
        raise ValueError("Unexpected source")
    policies = {}
    for arm in source.STUDENTS:
        old = prior["students"][arm]
        samples = list(trials(y, outputs[arm], outputs["dino"], old["models"], routers))
        policies[arm] = {
            str(c): select(y, samples, c, old["budgets"][str(c)])
            for c in risk.CAPACITIES
        }
    save_result(
        "policies.json",
        {
            "config": CONFIG,
            "prior_sha256": fingerprint(),
            "source_counts": bands(y).sum(1).tolist(),
            "policies": policies,
        },
        directory=OUTPUT,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        train()
