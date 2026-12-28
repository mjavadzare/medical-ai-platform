import itertools

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.selective import (
    decisions,
    features,
    fit_error,
    risk_curve,
    thresholds,
    uncertainty,
)


def test_uncertainty_distinguishes_disagreement_from_entropy():
    p = np.eye(5)[:2]
    members = np.stack([p, p[::-1]])
    mean, x = features(members)
    _, same = features(np.stack([mean, mean]))
    np.testing.assert_allclose(x[:, :3], same[:, :3])
    np.testing.assert_allclose(x[:, 3], np.log(2))
    np.testing.assert_allclose(same[:, 3], 0)
    with pytest.raises(ValueError):
        features(members * 0.1)


def test_learned_error_is_invariant_to_repeated_orders():
    x = np.eye(10)
    y = np.arange(10) % 2
    a = uncertainty(x, fit_error(x, y, 1))["learned"]
    b = uncertainty(x, fit_error(np.tile(x, (5, 1)), np.tile(y, 5), 5))["learned"]
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert min(a[y == 1]) > max(a[y == 0])


def test_tie_averaging_matches_exhaustive_ordering():
    scores = np.array([1.0, 1.0, 1.0, 0.0, 2.0])
    bad = np.array([1, 0, 1, 0, 0])
    expected = np.mean(
        [
            np.cumsum([0, *v, 0]) / np.arange(1, 6)
            for v in itertools.permutations(bad[:3])
        ],
        axis=0,
    )
    np.testing.assert_allclose(risk_curve(bad, scores), expected)
    np.testing.assert_allclose(risk_curve(bad, np.ones(5)), bad.mean())
    with pytest.raises(ValueError):
        risk_curve(bad, scores * np.nan)


def test_frozen_cutoffs_and_undefined_metrics():
    s = np.array([0, 0, 1, 1, 1])
    cuts = thresholds(s)
    assert cuts["80"] == 1
    y = np.arange(5)
    pred = np.array([1, 1, 1, 2, 4])
    r = decisions(y, pred, s, cuts["80"])
    assert (
        r["kept"] == 2
        and r["risk"] == 0.5
        and r["error_capture"] == pytest.approx(2 / 3)
    )
    assert r["retained_miss_rate"] is None
    assert r["referred_by_grade"] == [0, 0, 1, 1, 1]
    assert decisions(y, pred, s, 0)["risk"] is None
    assert decisions(y, pred, s, 2)["kept_misses"] == 1
    with pytest.raises(ValueError):
        thresholds([np.nan])
