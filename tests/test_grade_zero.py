import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import grade_zero as z


def test_profile_counts_and_standalone_terms():
    y = np.array([0, 0, 0, 1, 2, 3, 4])
    a = np.array([0, 1, 3, 0, 2, 0, 3])
    b = np.array([3, 0, 2, 1, 0, 4, 2])
    w = np.array([1, 1, 0, 1, 0, 1, 0], bool)
    p = z.profile(y, a, b, w)
    assert p["zero_rescued"] == p["zero_lost"] == 1
    assert p["zero_to_severe"] == pytest.approx(2 / 3)
    assert p["false_zero"] == 0
    np.testing.assert_allclose(
        [p[k] for k in z.MEASURES],
        z.terms(y, np.where(w, b, a)).sum(0) / z.denominators(y),
    )
    mix = z.profile(y, a, b, np.full(len(y), 0.25))
    np.testing.assert_allclose(
        mix["confusion"],
        sum(
            t * np.array(z.profile(y, x, x, w)["confusion"])
            for t, x in [(0.75, a), (0.25, b)]
        ),
    )
    with pytest.raises(ValueError):
        z.profile(y, a, b, w[:-1])


def test_guard_prevents_new_severe_misses_but_can_hide_nonzero():
    p = np.array(
        [
            [0.2, 0.8, 0, 0, 0],
            [0.2, 0, 0, 0.8, 0],
            [0.2, 0, 0, 0, 0.8],
            [0.1, 0.9, 0, 0, 0],
        ]
    )
    assert z.decision(p, 4).tolist() == [0, 3, 4, 1]
    assert z.decision(p, 4, False).tolist() == [0, 0, 0, 1]
    np.testing.assert_array_equal(z.decision(p), p.argmax(1))
    with pytest.raises(ValueError):
        z.decision(p * 2)


def test_select_pooled_limit_and_smaller_tie_break():
    row = {
        str(f): {
            "macro_recall": 0.5 if f == 1 else 0.7 if f < 8 else 0.9,
            "false_zero": 0.1 if f == 1 else 0.12 if f < 8 else 0.13,
        }
        for f in z.GRID
    }
    assert z.select([row, row])["factor"] == 2


def test_auc_and_ranking_are_conditioned_on_true_grade_zero():
    y = np.array([0, 0, 2, 4])
    p = np.array(
        [[0.8, 0.2, 0, 0, 0], [0.4, 0.6, 0, 0, 0], [0.1, 0, 0.9, 0, 0], [0, 0, 0, 0, 1]]
    )
    eyes = np.repeat(np.eye(5)[[0, 0, 2, 4]][:, None], 2, axis=1)
    report = z.ranking(y, eyes, p)
    assert report["auc"] == report["auc_12"] == report["auc_34"] == 1
    assert report["zero_second"] == report["patient_wrong_eyes_zero"] == 0.5
    assert report["patient_wrong_eye_warning"] == 0
    with pytest.raises(ValueError):
        z.validate(y[:2])
