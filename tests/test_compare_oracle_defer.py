import pytest

from modules.diabetic_retinopathy.evaluation import compare_oracle_defer as c


def test_summarize_uses_ratio_of_matched_means():
    bounds = [{"oracle_cost": 0.7, "floor": 0.5}, {"oracle_cost": 0.5, "floor": 0.5}]
    queues = {
        "direct": [{"cost": 0.8}, {"cost": 0.6}],
        "other": [{"cost": 1.0}, {"cost": 0.8}],
    }
    methods = c.summarize(bounds, queues, 0.8)["methods"]
    assert methods["direct"]["capture"] == pytest.approx(0.5)
    assert methods["direct"]["workload"] == pytest.approx(0.1)
    assert methods["other"]["capture"] == pytest.approx(-0.5)


def test_legacy_rows_are_unique_and_indexed():
    rows = c.controls()
    assert len(rows) == 2400
    assert rows["eyepacs", "joint", 10, 100, "dino"]["retained_error"] is None
    assert rows["odir", "joint", 50, 20, "dro"]["dino_patients"] == 297
