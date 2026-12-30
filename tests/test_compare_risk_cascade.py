import numpy as np

from modules.diabetic_retinopathy.evaluation import compare_risk_cascade as study


def test_measure_counts_and_denominators():
    y = np.arange(5)
    base = np.array([1, 1, 1, 2, 4])
    sent = np.array([False] * 4 + [True])
    route = study.cascade.Route(np.array([True, True, False, True, False]), sent)
    pred = route.complete(base, np.array([4]))
    row = study.measure(y, pred, route, base, sent)
    assert row["exits"] == 3 and row["referrals"] == 1
    assert row["zero_rescues"] == row["corrected"] == row["new_errors"] == 1
    assert row["severe_to_zero"] == row["severe_miss_rate"] == 0.5
    assert row["false_zero"] == 0.5 and row["patient_cost"] == 7 / 5
    assert study.summarize([row, row])["confusion"][3][0] == 1


def test_frozen_stream_keeps_backward_compatibility(monkeypatch):
    pair = (object(), ("site", object(), "joint", [], {}, None, None))
    monkeypatch.setattr(study.frozen, "frozen_batches", lambda: iter([pair]))
    assert list(study.frozen.frozen_forecasts()) == [pair[1]]
