from itertools import combinations

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import oracle_defer as o


def brute(pair, c):
    k = o.risk.budget(len(pair.y), c)
    values = []
    for ids in combinations(range(len(pair.y)), k):
        pred = np.where(np.isin(np.arange(len(pair.y)), ids), pair.b, pair.a)
        loss = o.risk.losses(pair.y, pred)
        values.append([loss[:, 0].sum(), loss[:, 1].sum(), (pred != pair.y).mean()])
    values = np.array(values)
    best = values[:, 0].min()
    over = values[values[:, 0] == best, 1]
    return best / len(pair.y), over.min(), over.max(), values[:, 2].min()


def test_exhaustive_cost_error_and_tie_bounds():
    rng = np.random.default_rng(22)
    for _ in range(30):
        pair = o.Pair(*rng.integers(0, 5, size=(3, 8)))
        profile = pair.profile()
        assert profile["floor"] == pytest.approx(
            (profile["both_wrong"] + 4 * profile["shared_misses"]) / 8
        )
        for cap in o.risk.CAPACITIES:
            b = pair.bounds(cap)
            assert tuple(
                b[k]
                for k in ("oracle_cost", "min_overcalls", "max_overcalls", "min_error")
            ) == pytest.approx(brute(pair, cap))
            assert b["min_overcalls"] <= b["oracle_overcalls"] <= b["max_overcalls"]
            assert b["optional_cost"] == pytest.approx(b["floor"] + b["capacity_loss"])
            assert b["oracle_cost"] == pytest.approx(
                b["optional_cost"] + b["forced_loss"]
            )


def test_rescue_can_outweigh_correcting_a_grade():
    p = o.Pair(
        np.array([4, 2, 0, 1, 3]), np.array([1, 1, 0, 1, 2]), np.array([3, 2, 3, 1, 1])
    )
    profile = p.profile()
    assert profile["both_wrong"] == 2 and profile["shared_misses"] == 1
    assert profile["rescuable"] == 1
    b = p.bounds(20)
    assert b["oracle_error"] == 0.6 and b["min_error"] == 0.4
    assert b["capacity_loss"] == pytest.approx(0.2)
    assert p.queue(np.array([1, 0, 0, 0, 0]))["saved_units"] == 4
    q = p.queue(np.full(5, 0.2))
    assert q["harmed"] == 0.2 and q["helped"] == 0.4
    assert q["cost"] == pytest.approx(
        0.8 * profile["atto_cost"] + 0.2 * profile["dino_cost"]
    )


def test_forced_harm_and_invalid_inputs():
    p = o.Pair(np.zeros(5, int), np.zeros(5, int), np.ones(5, int))
    b = p.bounds(20)
    assert b["forced_loss"] == 0.2 and b["optional_cost"] == 0
    assert o.decompose(0, 0.2, 0.2, 0)["capture"] is None
    assert o.decompose(0, 0, 0, 0)["gap_share"] is None
    with pytest.raises(ValueError):
        o.decompose(1, 0.1, 0.2, 0)
    with pytest.raises(ValueError):
        o.Pair(p.y, p.a, p.b + 5)
    with pytest.raises(ValueError):
        p.queue(np.full(5, np.nan))


def test_bootstrap_matches_direct_reranking_with_repeated_patients():
    y = np.array([0, 0, 1, 1, 3, 4])
    scores = np.arange(6) % 2
    pair = o.Pair(y, np.array([3, 0, 0, 1, 0, 3]), np.array([0, 1, 4, 1, 3, 0]))
    x, z = pair.costs()
    trials = [(scores, x[:, 0], z[:, 0])] * 5
    draws = 45
    result = o.bootstrap(y, trials, draws)

    def direct(ix):
        p = o.Pair(y[ix], pair.a[ix], pair.b[ix])
        cost = p.queue(o.risk.refer(scores[ix], 20))["cost"]
        return cost - p.bounds(20)["oracle_cost"]

    expected = [
        direct(ix)
        for batch in o.robust_metrics.resamples(y, draws, observed_only=True)
        for ix in batch
    ]
    assert result["gap"]["ci95"] == pytest.approx(np.quantile(expected, [0.025, 0.975]))
    assert result["gap"]["estimate"] == pytest.approx(direct(np.arange(len(y))))
    assert result["floor"]["estimate"] == pytest.approx(pair.profile()["floor"])
    with pytest.raises(ValueError):
        o.bootstrap(y, trials[:-1], draws)
