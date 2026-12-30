import numpy as np
import pytest
from sklearn.metrics.pairwise import rbf_kernel

from modules.diabetic_retinopathy.evaluation import representation_geometry as g


def test_debiased_cka_invariances_and_pairing():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(80, 15))
    q, _ = np.linalg.qr(rng.normal(size=(15, 15)))
    a = g.centered_gram(x)
    np.testing.assert_allclose(a.sum(1), 0, atol=1e-10)
    assert not np.diag(a).any()
    b = g.centered_gram(4 * x @ q + 5)
    assert g.alignment(a, b) == pytest.approx(1)
    idx = rng.permutation(80)
    assert abs(g.alignment(a, b[np.ix_(idx, idx)])) < 0.1
    with pytest.raises(ValueError):
        g.alignment(a, b[:-1, :-1])
    with pytest.raises(ValueError):
        g.centered_gram(x[:3])


def test_entropy_of_singular_values_and_variance_fraction():
    x = np.vstack([np.eye(4), -np.eye(4)])
    assert g.spectrum(x) == pytest.approx({"rank": 4, "pc1": 0.25})
    assert g.spectrum(x[:, :1]) == pytest.approx({"rank": 1, "pc1": 1})
    with pytest.raises(ValueError):
        g.spectrum(x * 0)


def test_unbiased_mmd_removes_self_pairs_and_coral_ignores_translation():
    x = np.arange(18, dtype=float).reshape(6, 3)
    y = x + 1
    kernel = rbf_kernel(np.vstack([x, y]), gamma=1 / 10)
    expected = 2 * (kernel[:6, :6].sum() - 6) / 30 - 2 * kernel[:6, 6:].mean()
    assert g.distance(x, y, 5) == pytest.approx({"mmd2": expected, "coral": 0})
    assert g.distance(x, x, 5)["mmd2"] < 0
    assert g.distance(x, 2 * x, 5)["coral"] > 0
    with pytest.raises(ValueError):
        g.distance(x, y, 0)


def test_domain_comparison_uses_only_zeros_except_source_scaling():
    rng = np.random.default_rng(17)
    y = np.arange(100) % 2
    x = rng.normal(size=(100, 8))

    def cohort(x):
        return g.data.Cohort(y, {k: x for k in g.data.ENCODERS})

    target = x + 3
    a = g.compare(cohort(x), cohort(target), "dinov3")
    target[y != 0] = 1e6
    assert g.compare(cohort(x), cohort(target), "dinov3") == a
    assert a["domain"]["auc"] > 0.99
