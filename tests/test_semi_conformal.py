import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import semi_conformal as semi


def test_exact_donor_ties_and_residual_transfer():
    pseudo = np.array([0.125, 0.375, 0.5, 0.25, 0.75])
    observed = np.array([0.25, 0.375, 0.875])
    np.testing.assert_allclose(
        semi.donor_scores(pseudo, observed, 2), [[0.375, 0.25], [1.125, 0.75]]
    )


def test_only_observed_grades_recovers_split_conformal():
    rng = np.random.default_rng(3)
    for n in [5, 10, 20, 100]:
        p = rng.dirichlet(np.ones(5), n)
        y = rng.integers(5, size=n)
        q = cp.quantile(1 - p[np.arange(n), y], 90)
        assert set(semi.cutoffs(p, y).values()) == {q}


def test_hand_computed_pool_and_rank_control():
    # Ten donors include one low-probability true label. The nearest donor
    # for each remaining row has that error, while its four neighbors do not.
    p = np.array(
        [[0.8, 0.05, 0.05, 0.05, 0.05]]
        + [[0.6, 0.1, 0.1, 0.1, 0.1]] * 9
        + [[0.8, 0.05, 0.05, 0.05, 0.05]] * 90
    )
    y = np.array([1] + [0] * 9)
    cuts = semi.cutoffs(p, y)
    assert cuts["semicp"] == pytest.approx(0.95)
    assert cuts["neighbors5"] == pytest.approx(0.95)
    assert cuts["pseudo"] == pytest.approx(0.4)
    assert cuts["rank_control"] == pytest.approx(0.95)


def test_soft_cdf_matches_explicit_threshold_search_with_ties():
    p = np.random.default_rng(1).dirichlet(np.ones(5), 50)
    p = np.repeat(p, 2, axis=0)
    y = np.arange(20) % 5
    scores = 1 - p
    for q in np.unique(scores):
        f = ((scores <= q) * p).sum(1)
        observed = scores[np.arange(len(y)), y] <= q
        if f.mean() + observed.mean() - f[: len(y)].mean() >= 0.91 - 1e-12:
            break
    assert semi.cutoffs(p, y)["soft_corrected"] == q
    np.testing.assert_allclose(
        list(semi.cutoffs(p, y).values()),
        list(semi.cutoffs(np.vstack([p[:20], p[20:][::-1]]), y).values()),
    )


def test_invalid_grades_or_pool_fail_closed():
    p = np.full((10, 5), 0.2)
    for y in [np.arange(6), np.zeros(11, int), np.zeros(6), np.zeros((6, 1), int)]:
        with pytest.raises(ValueError):
            semi.cutoffs(p, y)
    with pytest.raises(ValueError):
        semi.cutoffs(p * 2, np.arange(5))
