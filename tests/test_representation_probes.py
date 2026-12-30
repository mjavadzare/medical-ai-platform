import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from modules.diabetic_retinopathy.evaluation import representation_probes as p


def test_patient_features_preserve_fields_and_eye_invariance():
    x = torch.arange(24).reshape(3, 2, 2, 2)
    result = p.data.bilateral(x.flatten(0, 2), 3, 2)
    np.testing.assert_array_equal(result, x.double().mean(1).numpy())
    np.testing.assert_array_equal(
        result, p.data.bilateral(x.flip(1).flatten(0, 2), 3, 2)
    )
    with pytest.raises(ValueError):
        p.data.bilateral(x.flatten(0, 2)[:-1], 3, 2)


def test_auc_draws_with_ties_and_repeats():
    y = np.array([0, 1, 0, 1, 3, 3])
    s = np.array([1, 1, 2, 3, 0, 2])
    ix = np.array([np.arange(6), [2, 1, 2, 3, 4, 4], [0, 1, 0, 1, 5, 5]])
    np.testing.assert_allclose(
        p.auc_draws(y, s, ix), [roc_auc_score(y[i] == 0, s[i]) for i in ix]
    )
    assert p.interval(y, [(ix[0], s, s)], draws=70) == [0, 0]
    with pytest.raises(ValueError):
        p.auc_draws(y, s, ix[:, ::-1])


def test_target_labels_cannot_change_their_held_out_scores():
    rng = np.random.default_rng(4)
    y = np.arange(50) % 2
    x = rng.normal(size=(50, 6))
    seen = []
    for train, test in p.folds(y):
        other = y.copy()
        other[test] = 1 - other[test]
        np.testing.assert_allclose(
            p.local_scores(x, y, train, test), p.local_scores(x, other, train, test)
        )
        seen.extend(test)
    assert sorted(seen) == list(range(50))
    with pytest.raises(ValueError, match="leakage"):
        p.local_scores(x, y, train, train)


def test_budget_draw_stays_inside_training_fold():
    y = np.arange(300) % 3
    for train, test in p.folds(y == 0):
        idx = p.matched(y, train, np.random.default_rng(42))
        assert len(set(idx)) == 150 and (y[idx] == 0).sum() == 50
        assert not set(idx) & set(test)
