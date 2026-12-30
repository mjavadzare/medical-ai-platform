import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.matched_referral import accept
from modules.diabetic_retinopathy.training import risk_defer as r


def test_exact_capacity_ties_and_legacy_ranking():
    x = np.arange(23) % 3
    assert np.array_equal(r.refer(x, 20), ~accept(x))
    assert [r.refer(x, c).sum() for c in r.CAPACITIES] == [3, 5, 7, 10]
    with pytest.raises(ValueError):
        r.refer(np.array([1, np.nan]), 20)
    with pytest.raises(ValueError):
        r.refer(x, 50)


def test_selection_uses_final_errors_and_reports_infeasible():
    y = np.array([0, 1, 2, 3, 4])
    initial = r.losses(y, np.array([3, 1, 2, 3, 4]))
    gain = initial - r.losses(y, np.array([0, 1, 2, 1, 4]))
    assert gain[3].tolist() == [-5.0, 0.0, -1.0]
    parts = np.zeros((5, 3))
    parts[0, 1] = 1.0
    parts[3, 0] = 0.75
    old = np.arange(5)
    result = r.optimize([(initial, gain, parts, old)], y, 20)
    assert result["weights"] == [1, 0]
    assert result["selected"] == [0.0, 0.0, 0.0]
    assert result["unconstrained"] == pytest.approx([1.2, 1 / 3, 0.5])
    assert result["shortfall"] == 0
    bad = r.optimize([(initial, gain * 0, parts, old)], y, 20)
    assert bad["shortfall"] == 0.01 and bad["feasible_pairs"] == 0
    assert bad["weights"] == [0, 0]


def test_unconstrained_policy_has_no_surcharge():
    x = np.arange(15).reshape(5, 3)
    assert np.array_equal(r.score(x, [0, 0]), x[:, 0])
    assert r.objective([0.1, 0.22, 0.1], [0.4, 0.23, 0.1], [0, 0])[0] == 0
    assert r.objective([0.1, 0.22, 0.12], [0.4, 0.23, 0.1], [0, 0])[0] == 0.02
