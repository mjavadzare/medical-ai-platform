import numpy as np
import pytest

from modules.diabetic_retinopathy.training import train_lesion as study


def test_expert_only_changes_joint_low_calls():
    p = np.eye(5)[[1, 2, 3, 0]]
    p[0] = [0, 0.6, 0, 0, 0.4]
    d = np.eye(5)[[2, 4, 0, 0]]
    scores = np.array([0.7, 0.8, 0.9, 0.5])
    assert study.review(p, d, scores, 0.5).tolist() == [4, 4, 0, 0]
    assert study.review(p, d, scores, None).tolist() == [2, 4, 0, 0]
    with pytest.raises(ValueError):
        study.review(p, d, scores * np.nan, 0.5)


def test_referral_constraint_and_fallback():
    y = np.array([0, 0, 1, 2, 3])
    p = np.eye(5)[[0, 0, 1, 2, 0]]
    scores = [np.array([0.9, 0.8, 0.6, 0.4, 0.64])]
    masks = {"useful": y == 3, "harmful": np.arange(5) == 0}
    trials = [(p, p, masks)]
    assert study.select(y, trials, scores, "useful")["selected"]["threshold"] == 0.6
    result = study.select(y, trials, scores, "harmful")
    assert result["selected"] == result["baseline"]
    assert not result["fixed"]["feasible"]
