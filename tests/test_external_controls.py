import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.external_controls import (
    classification,
    cutoff,
    decisions,
)


def test_locked_negatives_and_ties():
    y = np.array([0] * 40 + [4, 4])
    s = np.array([0.3] * 37 + [0.6, 0.6, 0.7, 0.6, 0.8])
    p = np.zeros((len(s), 5))
    p[:, 0] = 1 - s
    p[:, 4] = s
    thresholds = {str(k): cutoff(y, p, k) for k in [2, 3]}
    assert thresholds == {"2": 0.6, "3": 0.6}
    p[-1] = [1, 0, 0, 0, 0]
    assert cutoff(y, p, 3) == 0.6
    scores = decisions(y, p, thresholds)
    assert scores["specificity3"] == 0.975
    assert scores["sensitivity3"] == 0
    with pytest.raises(ValueError, match="negatives"):
        cutoff(y[-2:], p[-2:], 3)


def test_invalid_probability_rows_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        classification(np.arange(5), np.eye(5) * 1.01, None)
