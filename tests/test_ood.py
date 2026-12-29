import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import ood


def test_fixed_cutoff_and_ties():
    a = np.ones(20)
    row = ood.detect(a, a, a)
    assert row == {"auroc": 0.5, "fpr95": 1, "negative_flag": 0, "positive_flag": 0}
    row = ood.detect(a * 3, a, a * 2)
    assert row["auroc"] == 1 and row["fpr95"] == row["positive_flag"] == 0
    with pytest.raises(ValueError):
        ood.detect(a, a, a * np.nan)


def test_domain_matched_quality_control():
    blocks = {
        k: {"confidence": np.ones(10) * v}
        for k, v in {"cal": 0, "aptos": 1, "ddr": 3, "ungradable": 2}.items()
    }
    b = ood.benchmark(blocks)
    assert b["ungradable"]["confidence"]["auroc"] == 0
    assert b["ungradable_vs_aptos"]["confidence"]["auroc"] == 1


def test_tenth_neighbor_and_disagreement():
    x = np.eye(10)
    distance = ood.Distances(x, np.arange(10) % 5)(x)
    np.testing.assert_allclose(distance["knn"], np.sqrt(2))
    assert np.isfinite(distance["mahalanobis"]).all()
    logits = np.zeros((2, 10, 5))
    p, s = ood.prediction(logits)
    np.testing.assert_allclose(s["disagreement"], 0)
    np.testing.assert_allclose(p, 0.2)
    assert "disagreement" not in ood.prediction(logits[:1])[1]
