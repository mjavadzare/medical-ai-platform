import numpy as np

from modules.diabetic_retinopathy.evaluation.compare_ood import classification, grading


def test_referrals_count_only_retained_low_grades():
    y = np.array([0, 1, 2, 3, 4])
    p = np.eye(5)[[0, 1, 2, 0, 0]]
    score = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    row = grading(y, p, score, 0.4, score, 0.4)
    assert row["severe_misses"] == 1 and row["severe"] == 2
    assert row["risk"] == 0.25 and row["agreement"] == 1
    assert grading(y, p, score, 0, score, 0.4)["risk"] is None


def test_referral_cut_uses_only_source_calibration():
    grades = {"cal": np.arange(5), "target": np.arange(5)}
    score = {"cal": np.arange(5) * 0.1, "target": np.ones(5) * 0.5}
    out = classification(grades, {"target": np.eye(5)}, score, score)
    assert out["target"]["retention"] == 0 and "cal" not in out
