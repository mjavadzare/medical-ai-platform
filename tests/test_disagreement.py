import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.training import disagreement as dr


def predictions():
    eyes = np.eye(5)[[[3, 1], [1, 2], [2, 2], [4, 0]]]
    p = np.eye(5)[[2, 3, 2, 4]]
    return eyes, p


def test_referral_gain_has_direction_and_severity_penalty():
    e, p = predictions()
    y = np.array([[3, 0], [3, 0], [2, 1], [2, 1]])
    d = np.eye(5)[[3, 1, 0, 2]]
    np.testing.assert_array_equal(dr.gain(y, (e, p), (e, d)), [5, -5, -1, 1])


def test_ablation_and_exchangeable_eye_features():
    e, p = predictions()
    x = dr.features(e, p)
    swapped = dr.features(e[:, ::-1], p)
    for arm in dr.ARMS:
        np.testing.assert_allclose(x[arm], swapped[arm])
    np.testing.assert_array_equal(x["eyes"][:, : x["patient"].shape[1]], x["patient"])
    np.testing.assert_array_equal(x["full"][:, :-7], x["eyes"])
    np.testing.assert_array_equal(
        x["full"][:, -3:], [[1, 0, 1], [0, 1, 1], [0, 0, 0], [0, 0, 0]]
    )
    with pytest.raises(ValueError):
        dr.features(e, p * 0.5)


def test_train_only_scaling_and_fixed_tiers():
    e, p = predictions()
    models = {
        name: dr.fit(x, np.array([5.0, -5.0, 0.0, 0.0]))
        for name, x in dr.features(e, p).items()
    }
    scores = dr.scores(e, p, json.loads(json.dumps(models)))
    assert set(scores) == {
        *dr.ARMS,
        "direct",
        "confidence",
        "boundary_first",
        "eye_warning",
    }
    np.testing.assert_array_equal(scores["boundary_first"], [6, 6, 0, 0])
    np.testing.assert_array_equal(scores["eye_warning"], [6, 0, 0, 0])
    assert scores["full"][0] > scores["full"][1]
    for arm in dr.ARMS:
        np.testing.assert_allclose(
            dr.scores(e[:1], p[:1], models)[arm], scores[arm][:1]
        )
