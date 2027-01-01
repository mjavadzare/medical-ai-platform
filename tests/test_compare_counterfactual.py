import numpy as np

from modules.diabetic_retinopathy.evaluation import compare_counterfactual as cf


def test_drift_is_paired_by_patient_before_resampling():
    a = np.array([[0.2, 0.1, 0.05], [0.1, 0.3, 0.15]])
    r = cf.drift_summary({"fusion": a, "consistent": a[::-1], "guarded": a + 0.1})
    assert r["fusion"]["sample"] == 3
    np.testing.assert_allclose(r["consistent"]["ci95"], 0)
    np.testing.assert_allclose(r["guarded"]["ci95"], 0.1)
    np.testing.assert_allclose(r["guarded"]["delta"], 0.1)
