import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_conformal import (
    exact,
    intervals,
    policy,
    set_results,
    summarize,
)
from modules.diabetic_retinopathy.evaluation.fit_conformal import lock
from modules.diabetic_retinopathy.evaluation.fit_selective import learn


def test_set_metrics_distinguish_coverage_and_accepted_singletons():
    y = np.arange(5)
    pred = np.array([0, 1, 0, 3, 2])
    sets = np.eye(5, dtype=bool)
    sets[0, :] = False
    sets[1, 2] = True
    r = set_results(y, pred, sets)
    assert r["set_coverage"] == 0.8
    assert r["empty"] == 1 and r["singletons"] == 3
    assert r["kept"] == 1 and r["risk"] == 0
    assert r["by_grade"] == [0, 1, 1, 1, 1]


def test_selective_and_severe_denominators():
    y = np.arange(5)
    pred = np.zeros(5, int)
    r = policy(y, pred, np.array([True, True, True, False, True]))
    assert r["retained_miss_rate"] == 1 and r["miss_fraction"] == 0.5
    assert r["risk"] == 0.75
    empty = policy(y, pred, np.zeros(5, bool))
    assert empty["risk"] is None and empty["miss_fraction"] == 0
    assert exact(0, 0) is None
    assert exact(0, 20)[0] == 0


def test_order_pooling_does_not_create_extra_independent_cases():
    rng = np.random.default_rng(12)
    a, b, c = rng.dirichlet(np.ones(5), size=(3, 5, 100))
    y = np.arange(100) % 5
    old = learn([a], y, [b])
    limits = lock(a, b, y, old)
    arm = summarize(y, [c, c], limits, old)
    assert arm["orders"] == 2 and arm["all"]["n"] == 200
    with pytest.raises(ValueError):
        intervals(arm)
