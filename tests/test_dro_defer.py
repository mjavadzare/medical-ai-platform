import numpy as np
import pytest

from modules.diabetic_retinopathy.training import dro_defer as d


def example():
    y = np.array([0] + [1] * 7 + [3, 4])
    pred = y.copy()
    pred[:3] = [1, 4, 2]
    initial = d.risk.losses(y, pred)
    parts = np.zeros((10, 3))
    parts[1, 0] = 100
    parts[2, 0] = 1
    parts[0, 1] = 1
    samples = [(initial, initial, parts, np.arange(10))] * 10
    return y, samples, d.risk.optimize(samples, y, 20)


def test_selects_worst_band_at_equal_cost_and_capacity():
    y, samples, prior = example()
    r = d.select(y, samples, 20, prior)
    assert r["feasible_pairs"] == len(d.GRID)
    assert r["mean_grid"]["weights"] == [0, 0]
    assert r["mean_grid"]["rates"] == r["dro"]["rates"]
    assert r["mean_grid"]["worst"] == 1
    assert r["dro"]["worst"] == pytest.approx(1 / 7)
    assert r["dro"]["weights"] == [2, 0]


def test_separate_fields_and_infeasibility():
    y, samples, _ = example()
    initial, gain, parts, old = samples[0]
    samples[1::2] = [(initial, gain * 0, parts, old)] * 5
    prior = d.risk.optimize(samples, y, 20)
    r = d.select(y, samples, 20, prior)
    assert r["dro"]["worst"] == 1
    assert r["dro"]["field_costs"][1][0] == 1
    samples = samples[1::2] * 2
    r = d.select(y, samples, 20, d.risk.optimize(samples, y, 20))
    assert r["shortfall"] == 0.01 and not r["feasible_pairs"]


def test_reject_incomplete_and_changed_controls():
    y, samples, prior = example()
    with pytest.raises(ValueError, match="seed"):
        d.select(y, samples[:-1], 20, prior)
    with pytest.raises(ValueError, match="replay"):
        d.select(y, samples, 20, {**prior, "patient": []})
    for invalid in (np.array([0, 1, 2]), np.array([0, 1, 4, 5])):
        with pytest.raises(ValueError, match="bands"):
            d.bands(invalid)
