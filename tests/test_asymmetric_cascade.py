import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import asymmetric_cascade as a


def test_rank_masks_match_explicit_leave_one_out_with_ties():
    rng = np.random.default_rng(7)
    for n in (8, 9, 10, 19, 25, 100):
        y = rng.integers(1, 5, n)
        y[0] = 0
        x, z = rng.integers(0, 16, size=(2, n + 10))
        masks = a.rank_masks(y, x, z)
        for i in range(n + 10):
            keep = (np.arange(n) != i) & (y > 0)
            calls = [s[i] > a.ranks.cutoff(s[:n][keep]) for s in (x, z)]
            assert masks["projected"][i] == calls[1]
            assert masks["agreement"][i] == all(calls)


def test_frontier_and_loss_sensitivity():
    values = np.array([[0, 0, 0], [-1, 1, -1], [0, 1, -1], [-1, 1, -1]])
    np.testing.assert_array_equal(a.pareto(values), [True, True, False, True])
    assert np.array_equal(a.loss(1), a.COST)
    assert a.loss(2)[4, 0] == 22 and a.loss(0.5)[3, 0] == 9.5
    assert np.all(a.COST[3:, 0] > a.COST[3:, 1])


def test_severe_guard_and_cost_can_each_veto_false_zero():
    y = np.r_[0, 0, 3, np.ones(49, int)]
    pred = np.ones(len(y), int)
    actions = np.zeros((2, len(y)), bool)
    actions[1, :3] = True
    assert a.select(y, pred, actions, historical=True)[0] == 0
    assert a.select(y, pred, actions, severe_guard=False, historical=True)[0] == 1
    assert a.select(y, pred, actions, severe_guard=False)[0] == 0
    actions[1, 2] = False
    assert a.select(y, pred, actions)[0] == 1
    assert a.select(np.minimum(y, 2), pred, actions)[0] == 0
    actions[1, 4:6] = True
    assert a.select(y, pred, actions, historical=True)[0] == 0
    actions[0, 1] = True
    with pytest.raises(ValueError):
        a.select(y, pred, actions)


def test_test_rows_cannot_change_selection_or_other_actions():
    fit = np.repeat([[0.1, 0.9, 0, 0, 0]], 20, axis=0)
    query = fit.copy()
    query[-1] = [0.19, 0.25, 0.2, 0.18, 0.18]
    y = np.r_[0, 0, 3, np.ones(7, int)]
    masks = {k: np.ones(20, bool) for k in ("agreement", "projected")}
    masks["agreement"][2:10] = False
    result, log = a.learn(y, fit, query, masks)
    assert result["selected"][0] and not result["selected"][-1]
    query[-1] = [0, 0, 0, 1, 0]
    updated, audit = a.learn(y, fit, query, masks)
    assert log == audit
    for key in result:
        np.testing.assert_array_equal(result[key][:-1], updated[key][:-1])
