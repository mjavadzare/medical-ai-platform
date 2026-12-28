import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import weighted_conformal as wcp


def test_uniform_reproduces_source_including_ties():
    rng = np.random.default_rng(72)
    for n in (9, 10, 19, 20, 280):
        s = np.round(rng.random(n), 1)
        cuts = wcp.thresholds(s, np.ones(n), np.ones(50))
        assert (cuts == cp.quantile(s, 90)).all()
    assert np.isinf(wcp.thresholds(np.ones(8), np.ones(8), np.ones(1))).all()


def test_query_mass_and_scale_invariance():
    scores = np.array([0.5, 0.2, 0.8, 0.9])
    weights = np.array([1.0, 8.0, 1.0, 0.0])
    query = np.array([0.0, 1.0, 2.0])
    for scale in (1, 7):
        np.testing.assert_array_equal(
            wcp.thresholds(scores, weights * scale, query * scale), [0.5, 0.8, np.inf]
        )
    assert (
        wcp.thresholds(scores, np.array([1.0, 8.0, 0.0, 0.0]), np.array([1.0]))[0]
        == 0.5
    )


def test_clipping_and_effective_size():
    s = np.arange(100) / 100
    zeros = np.zeros(len(s))
    test = np.array([0.0, 1000.0])
    raw, info = wcp.predict(s, zeros, test, clipped=False)
    clipped, other = wcp.predict(s, zeros, test, clipped=True)
    assert np.isinf(raw[1]) and np.isfinite(clipped[1])
    assert info["ess"] == 100 and info["largest_weight"] == 0.01
    assert info["infinite_fraction"] == 0.5 and other["infinite_fraction"] == 0


def test_logistic_odds_orientation_and_holdout_isolation():
    source = np.arange(20.0)[:, None]
    target = source[:10] + 25
    a, b, auc = wcp.log_ratios(source, target, source + 1, target - 1)
    assert auc == 1 and a.max() < b.min()
    c, d, _ = wcp.log_ratios(
        source, target, source + 1, np.vstack([target - 1, [[9999]]])
    )
    np.testing.assert_allclose(c, a)
    np.testing.assert_allclose(b, d[:-1])
    flat = np.ones((100, 2))
    a, b, auc = wcp.log_ratios(flat, flat[:20], flat, flat)
    np.testing.assert_allclose(np.r_[a, b], 0, atol=1e-7)
    assert auc == 0.5


def test_invalid_weights_fail():
    s = np.array([0.2, 0.4])
    for bad in ([0, 0], [1, -0.1], [np.nan, 2], [1], [np.inf, 1]):
        with pytest.raises(ValueError):
            wcp.thresholds(s, np.array(bad), np.ones(2))
