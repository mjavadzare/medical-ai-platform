import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from modules.diabetic_retinopathy.evaluation.compare_ordinal import qualifies
from modules.diabetic_retinopathy.evaluation.severity import (
    cross_fit,
    fold_ids,
    paired_draws,
    sampled_ap,
    severity_metrics,
)


def test_stratification_and_no_held_fold_cutoff_leakage():
    grades = np.repeat(np.arange(5), 20)
    ids = fold_ids(grades)
    np.testing.assert_array_equal(ids, fold_ids(grades))
    for i in range(5):
        np.testing.assert_array_equal(np.bincount(grades[ids == i]), [4] * 5)
    # Four fit folds have 48 negatives. Exclude the third highest including ties.
    score = np.zeros(100)
    fit_neg = np.flatnonzero((ids != 0) & (grades < 3))
    score[fit_neg[:4]] = [0.9, 0.85, 0.6, 0.6]
    score[(ids == 0) & (grades < 3)] = 1.0
    score[(ids == 0) & (grades == 3)] = 0.6
    score[(ids == 0) & (grades == 4)] = 0.61
    decision = cross_fit(grades >= 3, score, ids)
    assert not decision[(ids == 0) & (grades == 3)].any()
    assert decision[(ids == 0) & (grades == 4)].all()
    with pytest.raises(ValueError, match="negatives"):
        cross_fit(grades >= 3, score, np.zeros(100))


def test_sampled_ap_matches_sklearn_with_multiplicities_and_ties():
    positive = np.array([False, True, False, True, False])
    score = np.array([0.9, 0.3, 0.3, 0.1, 0.1])
    draws = np.array([[0, 1, 2, 3, 4], [1, 1, 2, 3, 3], [1, 2, 2, 2, 2]])
    expected = [average_precision_score(positive[ix], score[ix]) for ix in draws]
    np.testing.assert_allclose(sampled_ap(positive, score, draws), expected)


def test_metrics_distinguish_severity_boundary_from_grade_two():
    y = np.tile(np.arange(5), 5)
    guess = np.tile([0, 1, 2, 2, 1], 5)
    p = np.eye(5)[guess]
    eligible = y == 3
    views = {"original": p, "gray_96": np.eye(5)[y], "scale": p}
    metrics = severity_metrics(y, views, eligible, fold_ids(y))
    assert metrics["miss3"] == 10 and metrics["miss3_to_lt2"] == 5
    assert metrics["mae"] == 0.8
    assert metrics["sensitivity3"] == 0 and metrics["specificity3"] == 1
    assert metrics["drift3"] == 0.5
    draws = paired_draws(y, views, eligible, np.arange(len(y))[None, :])
    assert draws["primary"][0] == 0
    assert draws["macro_f1"][0] == pytest.approx(f1_score(y, guess, average="macro"))
    for k in ("mae", "drift3", "ap3"):
        assert draws[k][0] == pytest.approx(metrics[k])


def test_replacement_requires_both_comparators_and_both_drifts():
    ref = {
        "mae": 0.45,
        "ap3": 0.69,
        "macro_f1": 0.6,
        "auroc": 0.97,
        "primary": 0.045,
        "drift3": 0.04,
    }
    control = {**ref, "ap3": 0.70, "primary": 0.075}
    candidate = {**ref, "mae": 0.44, "ap3": 0.71}
    assert qualifies(candidate, control, ref)
    for key, fail in {
        "mae": 0.45,
        "ap3": 0.7,
        "macro_f1": 0.58,
        "auroc": 0.95,
        "primary": 0.046,
        "drift3": 0.041,
    }.items():
        assert not qualifies({**candidate, key: fail}, control, ref)
