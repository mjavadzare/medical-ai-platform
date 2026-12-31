import numpy as np

from modules.diabetic_retinopathy.evaluation import compare_lesion as study


def test_weighted_rank_statistic_matches_explicit_patient_resampling():
    high = np.array([0.7, 0.2, 0.9])
    low = np.array([0.5, 0.2, 0.7, 0.1])
    a = np.array([[1, 1, 1], [0, 2, 1], [3, 0, 0]])
    b = np.array([[1, 1, 1, 1], [2, 1, 0, 1], [0, 0, 4, 0]])
    result = study.auc_draws(study.rank_counts(high, low), a, b)
    expected = [
        study.roc_auc_score(
            [1] * 3 + [0] * 4, np.r_[np.repeat(high, p), np.repeat(low, q)]
        )
        for p, q in zip(a, b, strict=True)
    ]
    np.testing.assert_allclose(result, expected)


def test_paired_fast_reranking_matches_historical_algorithm():
    rng = np.random.default_rng(12)
    y = np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 4, 4])
    names = ("constrained", "specialist", "miss")
    trials = {name: [] for name in names}
    means = {}
    for _ in range(5):
        scores = rng.integers(0, 3, len(y))
        for k in names:
            trials[k].append(
                (
                    scores if k != "miss" else -scores,
                    *[
                        study.prev.terms(y, rng.integers(5, size=len(y)))
                        for _ in range(2)
                    ],
                )
            )
    for k, rows in trials.items():
        point = np.mean(
            [
                np.where(study.risk.refer(q, 20)[:, None], b, a).sum(0)
                for q, a, b in rows
            ],
            axis=0,
        ) / study.prev.denominator(y)
        means[k] = dict(zip(study.prev.METRICS, point, strict=True))
    old = study.prev.intervals(y, trials, means, 71)
    fast = study.paired(
        y,
        {k: ("miss" if k == "miss" else "constrained", v) for k, v in trials.items()},
        means,
        71,
    )
    for k, values in old.items():
        for metric, out in values.items():
            np.testing.assert_allclose(fast[k][metric]["ci95"], out["ci95"], atol=1e-12)


def test_reach_and_unrestricted_counterfactual_are_separate():
    y = np.array([1, 2, 3, 4])
    low = np.array([True, False, True, True])
    a = np.array([True, False, False, False])
    result = study.diagnostic(y, low, np.array([0.8, 0.9, 0.7, 0.1]), a, ~a)
    assert (
        result["shared"] == 2 and result["reached"] == 0 and result["miss_reached"] == 2
    )
    assert result["unrestricted_saved_50"] == result["unrestricted_overcalls_50"] == 1
