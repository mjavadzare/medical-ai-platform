import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.fit_selective import learn, split
from modules.diabetic_retinopathy.evaluation.selective import RULES


def test_groups_cannot_cross_split():
    y = np.arange(50) % 5
    fit, cal = split(y, np.arange(50))
    assert len(fit) == len(cal) == 25 and not set(fit) & set(cal)
    np.testing.assert_array_equal(np.bincount(y[fit]), np.full(5, 5))
    with pytest.raises(ValueError):
        split(y, np.arange(50) % 49)


def test_calibration_cannot_change_error_model():
    rng = np.random.default_rng(10)
    a, b, c = rng.dirichlet(np.ones(5), size=(3, 5, 50))
    labels = np.arange(50) % 5
    first = learn([a], labels, [b])
    second = learn([a], labels, [c])
    assert first["model"] == second["model"] and first["limits"] != second["limits"]
    assert set(first["limits"]) == set(RULES)
    for r in first["coverage"].values():
        for level, achieved in r.items():
            assert achieved <= int(level) / 100
