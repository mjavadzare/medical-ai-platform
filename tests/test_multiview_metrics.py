import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_multiview as trial
from modules.diabetic_retinopathy.evaluation import multiview_metrics as metrics


def test_patient_is_single_decision_and_distinct_from_worse_predicted_eye():
    y = np.array([[3, 3], [0, 1], [0, 4], [2, 0]])
    eyes = np.array([[0, 0], [0, 4], [0, 3], [2, 0]])
    baseline, losses = metrics.evaluate(y, eyes)
    assert baseline["eye_misses"] == 2
    assert baseline["patient_misses"] == 1 and baseline["patient_overcalls"] == 1
    assert baseline["patient_cost"] == 7 / 4
    assert losses.shape == (2, 4)
    joint, _ = metrics.evaluate(y, eyes, y.max(1))
    assert joint["patient_cost"] == 0
    assert joint["inconsistent"] == 3 and joint["boundary_disagreement"] == 2
    assert joint["eye_cost"] == baseline["eye_cost"]


def test_paired_patient_bootstrap_preserves_eyes_and_seeds():
    a = np.arange(100).reshape(5, 2, 10) % 5
    b = np.zeros_like(a)
    result = metrics.paired(a, b, draws=100)
    ix = np.random.default_rng(42).integers(10, size=(100, 10))
    for i, key in enumerate(("eye_mae", "patient_mae")):
        means = [a[:, i, sample].mean() for sample in ix]
        np.testing.assert_allclose(
            result[key]["ci95"], np.quantile(means, [0.025, 0.975])
        )
        assert result[key]["delta"] == a[:, i].mean()
    with pytest.raises(ValueError):
        metrics.paired(a, b[:4])


def test_referral_replaces_both_eyes_and_patient_together():
    p = np.array([[0.51, 0.49, 0, 0, 0], [0.6, 0, 0, 0.4, 0]] + [[1.0, 0, 0, 0, 0]] * 3)
    other = np.eye(5)[[3] * 5]
    eyes = np.repeat(p[:, None], 2, 1)
    expert = np.repeat(other[:, None], 2, 1)
    for rule, i in (("confidence", 0), ("direct", 1)):
        final, patient, n = metrics.route(eyes, p, expert, other, rule)
        assert n == 1 and patient[i] == 3 and patient.sum() == 3
        assert (final[i] == 3).all() and final.sum() == 6


def test_field_pooling_is_per_eye_before_patient_maximum():
    p = np.eye(5)[[0, 0, 4, 4, 1, 1, 2, 2]]
    assert trial.pooled(p).tolist() == [[0, 4], [1, 2]]
    with pytest.raises(ValueError):
        trial.summarize([{"method": "late", "seed": 10}])
