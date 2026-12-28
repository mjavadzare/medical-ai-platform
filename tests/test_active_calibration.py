import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import active_calibration as a
from modules.diabetic_retinopathy.evaluation import conformal as cp


def test_unique_even_for_tied_predictions_and_exhausted_strata():
    p = np.full((100, 5), 0.2)
    groups = a.strata(p)
    assert len(set(a.diversity(p, 50))) == 50
    called = []
    queries = a.active_queries(p, groups, lambda i: called.append(i) or 0, 100)
    for k, (i, _, _) in enumerate(queries, 1):
        assert called[-1] == i and len(set(called)) == k
    assert sorted(called) == list(range(100))


def test_active_choice_uses_only_previously_revealed_grades():
    p = np.random.default_rng(17).dirichlet(np.ones(5), 100)
    queues = a.strata(p)

    def run(y):
        return [i for i, _, _ in a.active_queries(p, queues, y.__getitem__, 20)]

    y = p.argmax(1)
    first = run(y)
    new = p.argmin(1)
    new[first[:10]] = y[first[:10]]
    assert run(new)[:11] == first[:11]
    assert run(p.argmin(1)) != first


def test_quantiles_and_label_costs():
    rng = np.random.default_rng(8)
    p = rng.dirichlet(np.ones(5), 100)
    y = rng.integers(5, size=100)
    calls = []
    rows = list(a.acquisitions(p, lambda i: calls.append(i) or y[i]))
    assert len(rows) == 25 and len(calls) == 100 + 4 * 50
    for name, n, q, k in rows:
        assert 0 <= q <= 1 and 0 <= k <= n
        if name == "random":
            assert q == cp.quantile(1 - p[np.arange(n), y[:n]], 90)
    for n in a.BUDGETS:
        s = rng.random(n)
        assert a.weighted_cut(s, np.arange(n) % 5) == cp.quantile(s, 90)
    with pytest.raises(ValueError):
        a.weighted_cut(np.arange(10), np.zeros(10, dtype=int))


def test_weighting_changes_uneven_tail_mass():
    groups = np.array([0] * 16 + [1, 2, 3, 4])
    s = np.arange(20) / 20
    assert a.weighted_cut(s, groups) == s[-1]
    assert cp.quantile(s, 90) == s[-2]
