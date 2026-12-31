import numpy as np
import pytest

from modules.diabetic_retinopathy.training import severe_rescue as sr


def test_two_fields_stay_in_same_fold_and_order():
    ids = np.tile(np.arange(5), 2)

    def predict(train, test):
        assert not set(train % 5).intersection(test % 5)
        return test

    result, refit = sr.crossfit(ids, lambda i: i, predict)
    np.testing.assert_array_equal(result, np.arange(10))
    np.testing.assert_array_equal(refit, result)
    with pytest.raises(ValueError):
        sr.crossfit(ids % 4, lambda i: i, predict)


def test_signed_benefit_models_harm():
    x = np.zeros((4, 2))
    low = np.array([True, True, False, False])
    model = sr.fit_router(x, low, np.ones(4, bool), low)
    miss, cross, gain = sr.components(x, low, model).T
    assert (miss[:2] > 0.5).all() and (miss[2:] == 0).all()
    assert (cross > 0.5).all()
    assert (gain[:2] > 0).all() and (gain[2:] < 0).all()


def fixture_trial():
    p = np.eye(5)[[0, 2, 0, 1, 4]]
    p[1] = [0, 0, 0.6, 0.1, 0.3]
    parts = np.zeros((5, 3))
    parts[1] = [0.8, 0.5, 1]
    return p, np.arange(5), parts, [1, 1], np.array([0, 3, 0, 1, 4])


def test_promotion_and_stable_budget():
    p, old, parts, scales, expert = fixture_trial()
    score, pred = sr.plan(p, old, parts, scales, 1, 0.8)
    assert pred.tolist() == [0, 4, 0, 1, 4]
    sent = sr.risk.refer(score, 20)
    assert sent.sum() == 1 and np.where(sent, expert, pred)[1] == 3
    score, pred = sr.plan(p, old, parts, scales, 0, None)
    np.testing.assert_array_equal(score, old)
    np.testing.assert_array_equal(pred, p.argmax(1))


def test_selection_and_harmful_fallback():
    choices, grid = sr.select(np.array([0, 3, 0, 1, 4]), [fixture_trial()])
    assert len(grid) == 25 and choices["selected"]["severe_miss_rate"] == 0
    assert choices["selected"]["weight"] > 0
    assert choices["promotion_only"]["threshold"] == 0.8
    choices, grid = sr.select(np.array([0, 2, 0, 1, 4]), [fixture_trial()])
    assert choices["selected"] == grid[0] and not grid[-1]["feasible"]


def test_guardrails():
    base = {"patient_cost": 0.4, "overcall_rate": 0.1, "severe_to_zero": 0.1}
    assert sr.feasible(dict(base, overcall_rate=0.12), base)
    for field, value in base.items():
        assert not sr.feasible({**base, field: value + 0.021}, base)
