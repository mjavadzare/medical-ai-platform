import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.risk_transitions import transitions


def test_same_miss_count_can_hide_changing_decisions():
    y = np.array([0, 0, 2, 3, 3])
    before = np.array([[1, 0, 1, 1, 0]], dtype=bool)
    after = np.array([[0, 0, 1, 0, 1]], dtype=bool)
    result = transitions(before, after, y, 200)
    severe = result["severe_miss_rate"]
    assert severe["fixed"] == severe["introduced"] == 1
    assert severe["delta"] == 0 and severe["ci95"] == [-1, 1]
    low = result["overcall_rate"]
    assert low["delta"] == pytest.approx(-1 / 3)
    assert low["unchanged_errors"] == 1
    assert low["fixed"] == 1 and low["introduced"] == 0
    with pytest.raises(ValueError):
        transitions(before, after[:, :-1], y)
