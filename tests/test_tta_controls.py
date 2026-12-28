import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation.compare_multisource import score
from modules.diabetic_retinopathy.evaluation.tta_controls import (
    MODELS,
    PRIMARY,
    moments,
    verify_static,
)


def test_training_statistics():
    x = torch.tensor([[1.0, 5.0], [3.0, 5.0]])
    mu, sd = moments(x)
    torch.testing.assert_close(mu, torch.tensor([2.0, 5.0]))
    torch.testing.assert_close(sd, torch.tensor([1.0, 0.0]))
    assert len(set(MODELS)) == 6 and PRIMARY in MODELS


def test_replay_rejects_different_calibration_or_order():
    y = np.arange(5)
    width = torch.full((5,), 180)
    keep = np.ones(5, bool)
    p = np.eye(5)
    cuts = {"2": 0.5, "3": 0.5}
    prior = {"seed": 10, "confusion": p.tolist(), **score(y, width, keep, p, cuts)}
    verify_static(prior, y, width, keep, p, cuts, 10)
    for q, seed in ((0.9 * p + 0.02, 10), (p, 20), (p[::-1], 10)):
        with pytest.raises(ValueError, match="Static"):
            verify_static(prior, y, width, keep, q, cuts, seed)
