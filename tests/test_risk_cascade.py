import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import risk_cascade as c


def test_protect_referrals_and_severe_grades():
    student = np.array([0, 1, 2, 3, 4, 1])
    q = np.arange(6.0)
    r = c.route(np.ones(6, bool), student, q)
    np.testing.assert_array_equal(r.sent, [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(
        r.complete(student, np.array([2, 1])), [0, 0, 0, 3, 2, 1]
    )
    with pytest.raises(ValueError):
        r.complete(student, student)
    with pytest.raises(ValueError):
        c.Route(np.ones(6, bool), r.sent)


def test_refill_preserves_fold_quota_and_ties_even_with_shortage():
    student = np.array([1, 1, 1, 1, 1, 1, 1, 1, 3, 1])
    fold = np.arange(10) % 2
    mask = np.ones(10, bool)
    mask[5] = False
    early = c.route(mask, student, np.ones(10), mode="early", fold=fold)
    np.testing.assert_array_equal(np.flatnonzero(early.sent), [5, 8])
    assert early.exits.sum() == 8
    mask[6] = False
    for mode, expected in (("early", [5, 6]), ("veto", [5, 8])):
        r = c.route(mask, student, np.ones(10), mode=mode, fold=fold)
        np.testing.assert_array_equal(np.flatnonzero(r.sent), expected)
        assert not (r.exits & r.sent).any()
    empty = c.route(
        np.zeros_like(mask),
        student,
        np.ones(10),
        mode="early",
        fold=np.zeros_like(fold),
    )
    np.testing.assert_array_equal(np.flatnonzero(empty.sent), [8, 9])


def test_reranked_delta_matches_complete_decisions():
    rng = np.random.default_rng(12)
    y = np.arange(60) % 5
    students = rng.integers(5, size=(5, len(y)))
    specialist = rng.integers(5, size=(5, len(y)))
    queues = rng.normal(size=students.shape)
    gates = rng.random((10, len(y))) < 0.45
    estimates = c.paired(y, students, queues, gates, draws=64)

    def brute(ix):
        rows = []
        for a, b, p in zip(students, specialist, queues, strict=True):
            sent = c.risk.refer(p[ix], 20)
            base = c.gz.profile(y[ix], a[ix], b[ix], sent)
            for mask in gates:
                r = c.route(mask[ix], a[ix], p[ix])
                grade = r.complete(a[ix], b[ix][r.sent])
                out = c.gz.profile(y[ix], grade, grade, sent)
                rows.append([out[k] - base[k] for k in c.ENDPOINTS])
        return np.mean(rows, axis=0)

    point = brute(np.arange(len(y)))
    boot = np.stack(
        [
            brute(ix)
            for group in c.robust_metrics.resamples(y, 64, observed_only=True)
            for ix in group
        ]
    )
    for i, key in enumerate(c.ENDPOINTS):
        assert estimates[key]["delta"] == pytest.approx(point[i])
        np.testing.assert_allclose(
            estimates[key]["ci95"], np.quantile(boot[:, i], [0.025, 0.975]), atol=1e-12
        )
    assert estimates["severe_miss_rate"]["delta"] == 0
    assert not c.checks(estimates)["passes"]
