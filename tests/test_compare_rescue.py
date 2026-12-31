import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_rescue as cr


def test_count_gross_changes_even_when_net_is_zero():
    y = np.array([0, 2, 3, 4])
    base = np.array([0, 4, 2, 4])
    pred = np.array([3, 1, 4, 0])
    sent = np.array([False, False, True, False])
    row = cr.measure(y, pred, base, base, sent, ~sent)
    assert row["saved"] == row["new_misses"] == 1
    assert row["new_overcalls"] == row["removed_overcalls"] == 1
    assert row["promoted"] == 1 and row["replaced"] == 1
    assert (
        row["severe_to_zero"] == row["severe_miss_rate"] == row["overcall_rate"] == 0.5
    )
    assert row["patient_cost"] == 2
    with pytest.raises(ValueError):
        cr.denominator(y[:2])


def test_reranking_intervals_include_displacement_and_identical_fallback():
    y = np.array([0, 1, 2, 3, 3, 4])
    student = np.zeros(6, int)
    scores = np.arange(6)
    trials = {}
    means = {}
    for key, priority in (
        ("constrained", scores),
        ("selected", scores),
        ("reverse", -scores),
    ):
        sent = cr.risk.refer(priority, 20)
        assert sent.sum() == 2
        pred = np.where(sent, y, student)
        means[key] = cr.measure(y, pred, student, student, sent, sent)
        trials[key] = [(priority, cr.terms(y, student), cr.terms(y, y))] * 5
    result = cr.intervals(y, trials, means, 64)
    assert all(v["ci95"] == [0, 0] for v in result["selected"].values())
    assert result["reverse"]["severe_miss_rate"]["delta"] == pytest.approx(2 / 3)
