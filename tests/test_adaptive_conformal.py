import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import conformal as cp


def test_nested_sample_is_disjoint_and_repeatable():
    idx = np.arange(215) * 2
    cal, test = ac.partition(idx, 110)
    assert len(test) == 115
    np.testing.assert_array_equal(np.sort(np.r_[cal, test]), idx)
    np.testing.assert_array_equal(ac.partition(idx, 110)[0], cal)
    assert not set(test) & set(cal)
    with pytest.raises(ValueError):
        ac.partition(np.zeros(200), 100)


@pytest.mark.parametrize("adaptive", [False, True])
def test_never_use_unavailable_labels(adaptive):
    initial = np.linspace(0, 1, 50)
    scores = np.tile([0.01, 0.92, 0.94, 0.96, 0.99], (60, 1))
    y = np.zeros(60, dtype=int)
    first = ac.rolling_sets(initial, scores, y, 10, adaptive)
    y[8:] = 4
    second = ac.rolling_sets(initial, scores, y, 10, adaptive)
    np.testing.assert_array_equal(first[:18], second[:18])
    assert np.any(first[18:] != second[18:])
    assert np.all(first[0] == (scores[0] <= cp.quantile(initial, 90)))


def test_feedback_changes_rank_and_forces_full_set_after_misses():
    initial = np.arange(50) / 50
    scores = np.tile([0.3, 0.7, 0.94, 0.97, 1.0], (10, 1))
    y = np.full(10, 4)
    adaptive = ac.rolling_sets(initial, scores, y, 1, True)
    fixed = ac.rolling_sets(initial, scores, y, 1, False)
    assert adaptive[1, 2] and not fixed[1, 2]
    assert adaptive[5].all()
    with pytest.raises(ValueError):
        ac.rolling_sets(initial, scores, y, 0, True)


def test_source_candidates_reused_without_reestimating_cutoffs():
    fit = np.arange(30) / 30
    cal = np.arange(100) / 250
    wrong = cal > 0.3
    cuts = cp.candidates(fit)
    assert cp.certify_grid(cuts, cal, wrong) == cp.certify(fit, cal, wrong)
    with pytest.raises(ValueError):
        cp.certify_grid(cuts[:-1], cal, wrong)
