import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_selective import (
    paired,
    probability_metrics,
    summarize,
)
from modules.diabetic_retinopathy.evaluation.fit_selective import learn


def test_paired_bootstrap_respects_equal_rankings():
    y = np.repeat(np.arange(5), 10)
    scores = np.linspace(0, 1, len(y))
    wrong = scores > 0.5
    result = paired(y, wrong, {"confidence": scores, "learned": scores**2}, draws=20)
    assert result == {"delta": 0.0, "interval_95": [0.0, 0.0]}
    assert probability_metrics(wrong, wrong.astype(float)) == {"brier": 0.0, "ece": 0.0}


def test_policy_counts_are_pooled_without_counting_members_as_cases():
    rng = np.random.default_rng(42)
    a, b, c = rng.dirichlet(np.ones(5), size=(3, 5, 100))
    y = np.arange(100) % 5
    lock = learn([a], y, [b])
    single = summarize(y, [c], lock)
    repeated = summarize(y, [c, c], lock)
    assert single["ensemble_f1"] == pytest.approx(repeated["ensemble_f1"])
    for name, arm in repeated["rules"].items():
        assert arm["aurc"] == pytest.approx(single["rules"][name]["aurc"])
        for k, r in arm["transferred"].items():
            first = single["rules"][name]["transferred"][k]
            assert r["kept"] == 2 * first["kept"]
            assert sum(r["referred_by_grade"]) + r["kept"] == 200
            assert r["risk"] == first["risk"]
    with pytest.raises(ValueError):
        summarize(y, [a, b], lock, primary=True)
