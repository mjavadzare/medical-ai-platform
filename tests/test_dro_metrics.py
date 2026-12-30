import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import dro_metrics as m


def test_recompute_max_after_seeds_and_reranking():
    y = np.array([0, 0, 2, 2, 3, 4])
    a = m.terms(y, np.array([1, 1, 2, 2, 0, 4]))
    change = m.terms(y, y) - a
    new = np.array([0, 0, 1, 0, 2, 0])
    old = np.array([1, 1, 0, 0, 0, 0])
    trials = [(new, old, a, change)] * 5
    point = m.paired(y, trials, draws=40)
    # Severe cost drops 2.5 to zero. New worst is the normal band with cost one.
    assert point["worst"]["delta"] == pytest.approx(-1.5)
    assert point["severe_miss_rate"]["delta"] == -0.5
    assert point["patient_cost"]["delta"] == pytest.approx(-3 / 6)
    assert point == m.paired(y, trials, draws=40)
    with pytest.raises(ValueError):
        m.paired(y, trials[:-1])


def test_seed_mean_before_max_and_identical_rules():
    y = np.array([0, 2, 4])
    queue = np.zeros((5, 3))
    base = np.zeros((5, 3, 6))
    base[:3, 0, 3] = 1
    base[3:, 1, 4] = 1
    result = m.estimate(
        (queue, base, base * 0, m.denominator(y)), np.array([[0, 1, 2]])
    )
    assert result[0, -1] == 0.6
    trials = [(q, q, b, b) for q, b in zip(queue, base, strict=True)]
    paired = m.paired(y, trials, draws=2)
    assert all(v["ci95"] == [0, 0] for v in paired.values())
    assert not m.decision(paired, 0.02)["passes"]
    paired["worst"]["ci95"] = [-1, -0.1]
    assert m.decision(paired, 0.02)["passes"]
    paired["severe_miss_rate"]["ci95"] = [0, 0.021]
    assert not m.decision(paired, 0.02)["passes"]
