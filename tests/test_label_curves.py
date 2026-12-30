import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from modules.diabetic_retinopathy.evaluation import label_curves as study


def test_nested_repeatable_random_budgets():
    pool = np.arange(2, 604, 2)
    for fold in range(5):
        full = study.prefix(pool, fold, 1, 200)
        assert len(set(full)) == 200 and set(full) <= set(pool)
        assert not np.array_equal(study.prefix(pool, fold, 2, 200), full)
        for b in study.BUDGETS:
            np.testing.assert_array_equal(study.prefix(pool, fold, 1, b), full[:b])
    with pytest.raises(ValueError):
        study.prefix(pool, 0, 0, 302)


def test_shared_grade_bootstrap_matches_explicit_auc_draws():
    y = np.array([0, 1, 0, 0, 1, 2, 2, 4])
    base = np.array([2, 1, 3, 2, 2, 1, 0, 2])
    scores = [base[::-1], np.arange(8)]
    actual = study.paired_draws(y, base, scores, 17, draws=10)
    rng = np.random.default_rng(17)
    counts = np.zeros((10, len(y)), dtype=int)
    for g in np.unique(y):
        n = int((y == g).sum())
        counts[:, y == g] = rng.multinomial(n, [1 / n] * n, size=10)
    expected = []
    for row in counts:
        ix = np.repeat(np.arange(len(y)), row)
        expected.append(
            np.mean([roc_auc_score(y[ix] == 0, s[ix]) for s in scores])
            - roc_auc_score(y[ix] == 0, base[ix])
        )
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_severe_rate_pools_patients_and_auroc_weights_folds_equally():
    y = np.array([0, 1, 0, 3, 4])
    m = study.metrics(y[:2], np.array([-1, 1]))
    n = study.metrics(y[2:], np.array([2, -1, 0]))
    out = study.summarize([[m, m], [n, n]], y)
    assert out["auc"] == out["zero_recall"] == out["severe_to_zero"] == 0.5
    assert out["false_zero"] == pytest.approx(2 / 3)
    assert out["repeat_sd"] == 0
