import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation.compare_multisource import (
    PAIRS,
    PRIMARY,
    comparisons,
    score,
)


def test_score_without_complete_sensitivity_subset():
    y = np.tile(np.arange(5), 2)
    p = np.eye(5)[y]
    width = torch.full((10,), 190)
    cuts = {"2": 0.7, "3": 0.9}
    result = score(y, width, y < 4, p, cuts)
    assert result["macro_f1"] == result["sensitivity3"] == result["specificity2"] == 1
    assert "unflagged_f1" not in result
    assert score(y, width, np.arange(10) < 5, p, cuts)["unflagged_f1"] == 1


def test_paired_differences():
    values = {}
    draws = {}
    for name in {n for pair in PAIRS for n in pair}:
        delta = 0.125 if name == PRIMARY[0] else 0.0
        values[name] = {"mean": {"macro_f1": 0.5 + delta}}
        draws[name] = {"macro_f1": np.array([0.25, 0.5, 0.75]) + delta}
    result = comparisons(values, draws)
    assert len(result) == 10
    assert result[0]["delta"]["macro_f1"] == 0.125
    assert result[0]["interval_95"]["macro_f1"] == [0.125, 0.125]
