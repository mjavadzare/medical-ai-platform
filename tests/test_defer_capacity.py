import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import defer_capacity as capacity


def test_curve_reproduces_tie_order_and_actual_replacements():
    score = np.array([0.1, 0.6, 0.6, 0.6, 0.9, 0.2, 0.3])
    student = np.array([1, 1, 5, 0, 0, 1, 0])
    other = np.array([0, 5, 0, 1, 1, 0, 0])
    result = capacity.curve(score, student, other)
    for i, budget in enumerate(capacity.BUDGETS):
        keep = np.zeros(len(score), dtype=bool)
        keep[np.argsort(score, kind="stable")[: len(score) * (100 - budget) // 100]] = (
            True
        )
        assert result[i] == np.where(keep, student, other).mean()
    with pytest.raises(ValueError):
        capacity.curve(score[:-1], student, other)
