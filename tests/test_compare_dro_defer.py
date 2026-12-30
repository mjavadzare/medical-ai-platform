from itertools import combinations

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as c


def test_uniform_and_ranked_costs_use_the_same_capacity():
    y = np.array([0, 1, 2, 3, 4, 4])
    a = np.array([0, 3, 2, 0, 2, 2])
    b = np.array([1, 1, 0, 3, 4, 2])
    queues = {"dro": np.arange(6)}
    outcomes, base, change = c.outcomes(y, a, b, queues, 20)
    assert outcomes["dro"]["patient_misses"] == 2
    assert outcomes["dro"]["severe_cost"] == pytest.approx(10 / 3)
    rows = []
    for pair in combinations(range(len(y)), 2):
        sent = np.isin(np.arange(len(y)), pair)
        rows.append((base + change * sent[:, None]).sum(0) / c.metrics.denominator(y))
    for key, expected in zip(
        c.metrics.METRICS[:-1], np.mean(rows, axis=0), strict=True
    ):
        assert outcomes["uniform"][key] == pytest.approx(expected)
    assert {k: v["dino_patients"] for k, v in outcomes.items()} == {
        "atto": 0,
        "dro": 2,
        "uniform": 2,
        "dino": 6,
    }


def test_aggregate_means_before_worst_band():
    seed = {"normal_cost": 1.0, "intermediate_cost": 0.2, "severe_cost": 0.5}
    other = {**seed, "normal_cost": 0, "severe_cost": 1}
    assert c.aggregate([seed, other])["worst"] == 0.75
