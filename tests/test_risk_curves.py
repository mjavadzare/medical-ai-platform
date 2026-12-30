import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import risk_curves as study


def test_partition_has_fixed_cost_and_matches_previous_support():
    train = np.arange(240)
    test = np.arange(240, 300)
    for size in (50, 100, 150):
        fit, cal, held = study.split(train, test, 1, 2, 200, size)
        assert (len(fit), len(cal)) == (size, 200 - size)
        np.testing.assert_array_equal(
            np.r_[fit, cal], study.prior.prefix(train, 1, 2, 200)
        )
        np.testing.assert_array_equal(fit, study.prior.prefix(train, 1, 2, size))
        assert len(set(np.r_[fit, cal, held])) == 260
    with pytest.raises(ValueError):
        study.split(train, train, 1, 2, 200, 100)
    with pytest.raises(ValueError):
        study.split(train, test, 1, 2, 100, 100)


def test_paired_resampling_preserves_grade_and_fold():
    y = np.array([0, 0, 1, 1, 0, 0, 3, 4])
    folds = [(None, np.arange(4)), (None, np.arange(4, 8))]
    diff = np.array([0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0, -0.2])
    out = study.paired(y, folds, diff)
    for key, expected in zip(study.RATES, (0.2, 0.05, -0.1), strict=True):
        assert out[key]["delta"] == pytest.approx(expected)
        assert out[key]["ci95"] == pytest.approx([expected, expected])


def test_unresolved_cases_stay_in_denominators():
    y = np.array([0, 0, 1, 2, 3, 4])
    calls = np.array([[1, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
    report = study.summarize(y, calls, 1)
    assert report["zero_recall"] == report["severe_to_zero"] == 0.25
    assert report["false_zero"] == 0.125
    assert report["above_10"] == report["finite_fits"] == 1
    assert report["call_fraction"] == pytest.approx(1 / 6)
