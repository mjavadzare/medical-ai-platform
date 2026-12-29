import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import referral_unit as study


def test_equal_view_budget_and_all_or_none_groups():
    p = np.eye(5)[np.zeros(20, dtype=int)]
    p[::4, :2] = [0.55, 0.45]
    t = np.eye(5)[np.full(20, 4)]
    for unit, size in study.UNITS.items():
        eyes, use = study.replace(p, t, "direct", unit)
        assert use.sum() == 4
        assert np.isin(use.reshape(-1, size).sum(1), [0, size]).all()
        assert use.reshape(-1, 4).any(1).sum() == 4 // size
        if size == 4:
            assert (eyes[-1] == 4).all()
    with pytest.raises(ValueError):
        study.replace(p[:-1], t[:-1], "confidence", "eye")


def test_published_unit_controls():
    root = study.data.OUTPUT
    result = study.compare_ood.read(root / "referral_unit.json")
    baseline = study.compare_ood.read(root / "comparison.json")["means"]
    assert len(result["runs"]) == 60
    assert result["means"] == study.study.summarize(result["runs"])
    for row in result["runs"]:
        assert row["dino_views"] == 80
        assert row["inconsistent"] == 0
        if row["method"].endswith("_patient"):
            assert row["dino_patients"] == 20
    assert result["means"]["prior_direct_image"] == baseline["prior_direct_cost"]
    assert result["means"]["prior_confidence_image"] == baseline["prior_soft"]
