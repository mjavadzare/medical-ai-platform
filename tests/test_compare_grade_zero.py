import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_grade_zero as c


def test_rerank_against_direct_simulation():
    y = np.array([0, 0, 0, 1, 2, 3, 4])
    x = np.array([0, 2, 4, 1, 0, 0, 4])
    z = np.array([1, 0, 0, 1, 2, 4, 0])
    q = np.arange(7) % 3

    def trial(scores):
        return [(scores, c.gz.terms(y, x), c.gz.terms(y, z))] * 5

    trials = {
        "original": trial(q),
        "constrained": trial(-q),
        "dro": trial(q),
        "guarded": trial(-q),
    }
    stats = c.paired(y, trials, 40)

    def direct(ix):
        rows = [
            c.gz.profile(y[ix], x[ix], z[ix], c.risk.refer(s[ix], 20)) for s in (-q, q)
        ]
        return [rows[0][k] - rows[1][k] for k in c.gz.MEASURES]

    draws = [
        direct(ix)
        for batch in c.robust_metrics.resamples(y, 40, observed_only=True)
        for ix in batch
    ]
    for i, k in enumerate(c.gz.MEASURES):
        assert stats["guarded_minus_constrained"][k]["delta"] == 0
        est = stats["constrained_minus_original"][k]
        assert est["delta"] == pytest.approx(direct(np.arange(len(y)))[i])
        assert est["ci95"] == pytest.approx(
            np.quantile(draws, [0.025, 0.975], axis=0)[:, i]
        )
    with pytest.raises(ValueError):
        c.paired(y, {**trials, "original": trial(q)[:-1]}, 40)


def test_both_heads_follow_patient_referral():
    y = np.array([0, 0, 2, 4])

    def forecast(idx):
        p = np.eye(5)[idx]
        return np.repeat(p[:, None], 2, axis=1), p

    row = c.diagnostics(
        y, forecast([0, 2, 2, 4]), forecast([3, 0, 2, 4]), np.array([0, 1, 1, 0], bool)
    )
    assert row["auc"] == row["zero_recall"] == row["both_eyes_zero"] == 1
    assert row["zero_rescued"] == 1
