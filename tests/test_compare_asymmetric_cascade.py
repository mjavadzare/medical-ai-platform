import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_asymmetric_cascade as study


def test_seed_specific_paired_changes_match_explicit_queue_resampling():
    rng = np.random.default_rng(123)
    y = np.arange(55) % 5
    student = rng.integers(0, 5, size=(5, len(y)))
    priority = rng.integers(0, 4, size=student.shape).astype(float)
    frequency = rng.random(student.shape)
    pairs = study.paired(y, student, priority, frequency, draws=64)

    def explicit(ix):
        changes = []
        for a, q, f in zip(student, priority, frequency, strict=True):
            sent = study.prior.risk.refer(q[ix], 20)
            candidate = (~sent) & np.isin(a[ix], [1, 2])
            true = y[ix]
            baseline = study.policy.COST[true, a[ix]]
            change = f[ix] * (study.policy.COST[true, 0] - baseline)
            changes.append((candidate * change).mean())
        return np.mean(changes)

    draws = [
        explicit(ix)
        for chunk in study.robust_metrics.resamples(y, 64, observed_only=True)
        for ix in chunk
    ]
    p = pairs["asymmetric"]
    assert p["delta"] == pytest.approx(explicit(np.arange(len(y))))
    np.testing.assert_allclose(p["ci95"], np.quantile(draws, [0.025, 0.975]))
    assert pairs["severe_miss_rate"]["delta"] == 0


def test_no_loss_for_unchanged_grades_and_positive_penalty_for_severe():
    for matrix in study.LOSSES.values():
        assert (np.diag(matrix) == 0).all()
        assert (matrix[3:, 0] > matrix[3:, 1]).all()
        assert (matrix[3:, 1] > matrix[3:, 2]).all()
    np.testing.assert_array_equal(study.LOSSES["asymmetric"][3:, 0], [12, 16])
