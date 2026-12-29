import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import shift_metrics as shift
from modules.diabetic_retinopathy.evaluation.matched_referral import accept


def test_decomposition_distinguishes_grade_mix_and_errors():
    both = np.eye(5) * 10
    one = both.copy()
    one[0] = [5, 5, 0, 0, 0]
    target = one.copy()
    target[0] *= 2
    target[4] = [10, 0, 0, 0, 0]
    result = shift.decompose(both, one, target)
    assert result["patient_error"]["components"]["fields"] == pytest.approx(0.1)
    assert result["patient_error"]["total"] == pytest.approx(20 / 60)
    assert result["patient_cost"]["total"] == pytest.approx(1)
    for v in result.values():
        assert sum(v["components"].values()) == pytest.approx(v["total"])
    pure = shift.decompose(one, one, one * np.arange(1, 6)[:, None])
    assert pure["patient_error"]["components"]["within_grade"] == pytest.approx(0)
    with pytest.raises(ValueError):
        shift.decompose(both, one, target * 0)


def test_stratified_reranking_matches_explicit_repeated_patients():
    rng = np.random.default_rng(2)
    y = np.arange(13) % 5
    ix = shift.strata(y, rng, 33)
    samples = [
        (rng.integers(0, 3, len(y)), rng.random((len(y), 8)), rng.random((len(y), 8)))
        for _ in range(5)
    ]
    got = shift.estimate(shift.trial(samples, y), ix)
    for i, idx in enumerate(ix):
        assert np.array_equal(np.bincount(y), np.bincount(y[idx]))
        assert np.all(np.diff(idx) >= 0)
        for j, (scores, a, b) in enumerate(samples):
            keep = accept(scores[idx])
            out = np.where(keep[:, None], a[idx], b[idx])
            np.testing.assert_allclose(
                got[i, j],
                [
                    1 - out[y[idx] == 0, shift.ERROR].mean(),
                    out[:, shift.ERROR].mean(),
                    out[:, shift.COST].mean(),
                ],
            )
    same = {"patient": samples, "direct": samples}
    labels = {k: y for k in ("both", "field1", "field2", "eyepacs")}
    delta = shift.bootstrap({k: same for k in labels}, labels, draws=33)
    for item in delta["patient"]["field_change"].values():
        assert item["ci95"] == [0, 0]
    assert delta["patient"] == delta["direct"]
