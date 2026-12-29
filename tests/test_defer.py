import numpy as np
import pytest

from modules.diabetic_retinopathy.training import defer


def test_cost_only_penalizes_severe_boundary_undercalls():
    y = np.array([0, 1, 2, 3, 4, 4, 2])
    pred = np.array([0, 0, 1, 2, 0, 3, 4])
    errors = defer.outcomes(y, pred)
    assert defer.cost(*errors).tolist() == [0, 1, 1, 5, 5, 1, 1]
    with pytest.raises(ValueError):
        defer.outcomes(y, pred + 1)


def test_router_subtracts_teacher_cost_without_teacher_input():
    p = np.array([[0.6, 0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.6, 0.1]])
    models = {
        key: {"weights": [0] * 14, "intercept": 0}
        for key in ("student_error", "student_miss", "teacher_error", "teacher_miss")
    }
    result = defer.scores(p, models)
    np.testing.assert_allclose(result["direct_cost"], [1.2, 0.4])
    np.testing.assert_allclose(result["student_cost"], [2.5, 0.5])
    np.testing.assert_allclose(result["error_gain"], [0, 0])
    for w in defer.WEIGHTS:
        np.testing.assert_allclose(result[f"gain_{w}"], [0, -(w - 1) / 2])
    with pytest.raises(ValueError):
        defer.scores(2 * p, models)


def test_risk_models_share_only_student_features():
    rng = np.random.default_rng(17)
    p = rng.dirichlet(np.ones(5), size=120)
    y = rng.integers(5, size=len(p))
    teacher = rng.integers(5, size=len(p))
    models = defer.fit(p, y, teacher)
    other = defer.fit(p, y, teacher[::-1])
    for name in ("student_error", "student_miss"):
        assert models[name] == other[name]
    assert models["teacher_miss"] != other["teacher_miss"]
    assert np.isfinite(defer.scores(p, models)["gain_5"]).all()
