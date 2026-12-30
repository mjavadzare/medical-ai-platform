from itertools import combinations

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_risk_defer as r


def test_uniform_expectation_is_exact_without_replacement():
    y = np.array([0, 0, 1, 3, 4, 2])
    a = np.array([3, 0, 2, 0, 4, 2])
    b = np.array([0, 3, 1, 3, 0, 3])
    for cap in r.risk_defer.CAPACITIES:
        masks = [
            np.isin(np.arange(len(y)), row)
            for row in combinations(range(len(y)), r.risk_defer.budget(len(y), cap))
        ]
        expected = r.summarize([r.measure(y, a, b, mask) for mask in masks])
        assert r.uniform(y, a, b, cap) == pytest.approx(expected)


def test_retained_error_is_separate_from_final_outcome():
    y = np.array([0, 1, 2, 3])
    a = np.array([0, 1, 3, 3])
    b = np.array([2, 1, 2, 0])
    sent = np.array([False, False, True, True])
    row = r.measure(y, a, b, sent)
    assert row["coverage"] == 0.5 and row["retained_error"] == 0
    assert row["patient_misses"] == 1 and row["patient_overcalls"] == 0
    assert row["patient_error"] == 0.25 and row["patient_cost"] == 1.25
    assert r.measure(y, a, b, np.ones_like(sent))["retained_error"] is None
