import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_severe as study


def test_fixed_decisions_independent_of_other_patients_and_expert_outside_queue():
    a = np.array([0, 1, 2, 3, 4, 1])
    b = np.array([3, 3, 1, 4, 1, 4])
    sent = np.array([0, 0, 1, 0, 0, 1], bool)
    calls = np.ones(len(a), bool)
    result = study.decisions({"selected": calls}, a, b, sent)
    assert result["selected"].tolist() == [0, 0, 1, 3, 4, 4]
    b[~sent] = 0
    for j in range(len(a)):
        ix = np.array([j])
        r = study.decisions({"selected": calls[ix]}, a[ix], b[ix], sent[ix])
        for k in ("selected", "constrained"):
            assert r[k][0] == result[k][j]
    with pytest.raises(ValueError):
        study.decisions({"selected": calls[:-1]}, a, b, sent)


def test_secondary_more_conservative_and_severe_sample_has_no_prevalence_metrics():
    y = np.full(500, 3)
    r = study.stats.assess(y, y, y, study.stats.ALPHA / 2)
    p = study.stats.assess(y, y, y)
    assert r["endpoints"]["zero"]["upper"] > p["endpoints"]["zero"]["upper"]
    out = study.measure(y, {"constrained": y}, np.zeros(500, bool), False)
    assert "zero_recall" not in out["methods"]["constrained"]
    assert "patient_cost" not in out["methods"]["constrained"]
    assert out["methods"]["constrained"]["by_grade"]["3"]["n"] == 500


def test_reference_partition_independence():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(310, 20))
    y = np.arange(300) % 5
    fields = [study.cascade.heads.Field(x[:100], y[:100] == 0)]
    dev = fields, x[100:200], y[100:200], x[200:300], y[200:], {}
    both, c = study.gates(dev, x[300:])
    single, d = study.gates(dev, x[300:301])
    for k in single:
        np.testing.assert_array_equal(single[k], both[k][:101])
    assert c[0] == d[0]
