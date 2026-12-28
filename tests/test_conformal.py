import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.conformal import (
    certify,
    quantile,
    retain,
    retain_severe,
    scores,
    set_limits,
    severe_limits,
    upper,
)


def test_rank_correction_ties_and_rare_grades():
    values = np.arange(10) / 10
    assert quantile(values, 90) == 0.9
    assert quantile(values, 95) == 1
    assert quantile(np.array([]), 90) == 1
    p = np.array([[0.4, 0.4, 0.1, 0.1, 0.0]])
    np.testing.assert_allclose(scores(p)["aps"], [[0, 0, 0.8, 0.8, 1.0]])
    assert set_limits(p, np.array([2]))["mondrian"]["90"] == [1] * 5
    with pytest.raises(ValueError):
        scores(p * 2)


def test_ordinal_sets_contiguous():
    p = np.random.default_rng(10).dirichlet(np.ones(5), size=100)
    for level in np.arange(0.1, 1, 0.05):
        for row in scores(p)["ordinal"] <= level:
            assert np.all(np.diff(np.flatnonzero(row)) == 1)


def test_exact_bound_and_no_selection():
    assert upper(0, 0, 0.05) is None
    assert upper(3, 3, 0.05) == 1
    assert upper(0, 100, 0.05) == pytest.approx(1 - 0.05**0.01)
    a = np.linspace(0, 1, 100)
    failed = certify(a, a, np.ones(100, bool))
    assert not retain(a, failed, 20).any()
    perfect = certify(a, a, np.zeros(100, bool))
    assert retain(a, perfect, 10).all()
    assert perfect["grid"][0]["kept"] == 10


def test_severe_denominator_ties_and_fallback():
    p = np.array([[0.8, 0.0, 0.0, 0.2, 0.0]] * 10 + [[0.2, 0.0, 0.0, 0.8, 0.0]] * 10)
    y = np.full(20, 3)
    record = severe_limits(p, y)["10"]
    assert record["missed"] == 0 and record["n"] == 20
    np.testing.assert_array_equal(retain_severe(p, record["cut"]), np.arange(20) >= 10)
    assert severe_limits(p, y * 0)["5"]["fallback"]
    assert retain_severe(p, 0).sum() == 10
