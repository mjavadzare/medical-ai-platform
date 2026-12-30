import numpy as np
import pytest
from scipy.special import expit

from modules.diabetic_retinopathy.evaluation import label_adaptation as a


@pytest.mark.parametrize("power", [-0.5, 0.5])
def test_coral_matches_dense_even_for_singular_covariance(power):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(10, 64))
    x -= x.mean(0)
    w = rng.normal(size=64)
    values, u = np.linalg.eigh(0.5 * np.cov(x.T) + 0.5 * np.eye(64))
    np.testing.assert_allclose(
        a.covariance_action(x, w, power), (u * values**power) @ u.T @ w
    )


def test_anchor_balanced_penalized_optimum():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(10, 16))
    labels = np.arange(10) < 2
    base = rng.normal(size=10)
    delta = a.residual(x, labels, base)
    design = np.column_stack((x, np.ones(10)))
    err = (expit(base + design @ delta) - labels) * np.where(labels, 2.5, 0.625)
    np.testing.assert_allclose(delta + a.prior.C * design.T @ err, 0, atol=2e-5)


def test_equal_scores_with_unobserved_label_changes_and_extra_test_rows():
    rng = np.random.default_rng(28)
    x = rng.normal(size=(36, 12))
    y = np.arange(36) % 3
    support = np.arange(10)
    test = np.arange(20, 28)
    fields = [a.Field(x[-8:], y[-8:] == 0)]
    out = a.adapt(fields, x, y, support, test)
    y[10:] = 4
    x[10:20] *= 100
    more = a.adapt(fields, x, y, support, np.r_[test, 11])
    assert set(out) == {"linear", "anchored", "joint", "prototype", "coral"}
    for key in out:
        np.testing.assert_allclose(out[key], more[key][:-1])
    np.testing.assert_allclose(out["linear"], a.prior.local_scores(x, y, support, test))
    fallback = a.adapt(fields, x, np.ones_like(y), support, test)
    np.testing.assert_allclose(fallback["coral"], out["coral"])
    for key in ("linear", "anchored", "prototype"):
        np.testing.assert_allclose(fallback[key], a.transfer(fields, x[test]))
    for bad in (test, np.r_[support, 0]):
        with pytest.raises(ValueError):
            a.adapt(fields, x, y, bad, test)


def test_prototype_prefers_nearest_standardized_centroid():
    x = np.array([[-1.0], [-3.0], [1.0], [3.0]])
    score = a.prototype(x, np.arange(4) < 2, np.array([[-2.0], [0.0], [2.0]]))
    np.testing.assert_array_equal(np.sign(score), [1, 0, -1])
