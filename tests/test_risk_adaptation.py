import numpy as np
import pytest
from scipy.stats import binom

from modules.diabetic_retinopathy.evaluation import risk_adaptation as risk


def test_projection_geometry():
    design = np.array([[1.0, 1.0], [-1.0, 1.0]])
    np.testing.assert_allclose(risk.projection(design, np.array([1.0, -3.0])), [-1, -1])
    np.testing.assert_allclose(
        risk.projection(design, np.array([1.0, 1.0])), [0, -2], atol=1e-8
    )
    np.testing.assert_array_equal(
        risk.projection(design, np.array([-2.0, -3.0])), [0, 0]
    )


def test_projection_with_redundant_correlated_constraints():
    design = np.array([[100.0, 1.0], [100.0, 1.0], [99.0, 1.0], [-100.0, 1.0]])
    delta = risk.projection(design, np.full(4, 2.0))
    np.testing.assert_allclose(delta, [0.0, -3.0], atol=1e-8)


def test_fit_matches_prior_and_constrains_severe_examples():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 14))
    y = np.arange(40) % 5
    fields = [risk.heads.Field(x[20:], y[20:] == 0)]
    a, b = np.arange(12), np.arange(12, 20)
    out = risk.fit_scores(fields, x[a], y[a], x[:20])
    old = risk.heads.adapt(fields, x, y, a, b)
    for key in ("anchored", "joint"):
        np.testing.assert_allclose(out[key][b], old[key])
    assert (out["projected"][a][y[a] >= 3] <= -1 + 1e-6).all()
    # Removing severe grades without changing binary labels leaves the anchor intact.
    no_severe = risk.fit_scores(fields, x[a], np.minimum(y[a], 2), x[b])
    np.testing.assert_allclose(no_severe["projected"], out["anchored"][b])
    single = risk.fit_scores(fields, x[a], np.zeros(len(a)), x[b])
    np.testing.assert_allclose(single["projected"], risk.heads.transfer(fields, x[b]))


def test_rank_boundaries_and_confidence_tail():
    assert np.isinf(risk.cutoff(np.arange(8)))
    assert risk.cutoff(np.arange(9)) == 8
    assert risk.cutoff(np.arange(19)) == 17
    assert risk.cutoff(np.arange(19), 20) == 18
    assert np.isinf(risk.cutoff(np.arange(18), 20))
    assert risk.confidence_rank(28) == 0 and risk.confidence_rank(29) == 1
    for n in range(201):
        k = risk.confidence_rank(n)
        assert binom.cdf(k - 1, n, 0.1) <= 0.05 < binom.cdf(k, n, 0.1)
    with pytest.raises(ValueError):
        risk.cutoff(np.array([np.nan]))


def test_ties_and_severity_fail_closed():
    source = np.r_[np.zeros(40), 0.0, 1.0, -1.0]
    p = np.r_[np.zeros(20), 1.0, 0.0, -1.0]
    grades = np.ones(40)
    calls = risk.rules(source, grades, {"projected": p}, 20)
    np.testing.assert_array_equal(calls["projected"][0], [True, False, False])
    assert not calls["severity"][1] and not calls["severity"][0].any()
    assert not calls["agreement"][0].any()
    assert not calls["confidence"][1]
    grades[20:] = 3
    enabled = risk.rules(source, grades, {"projected": p}, 20)
    assert enabled["severity"][1] and enabled["severity"][0].sum() == 1
    with pytest.raises(ValueError):
        risk.rules(source, grades, {"projected": p[:-1]}, 20)
