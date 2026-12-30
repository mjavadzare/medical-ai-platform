import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import grade_zero_shift as s


def test_axis_freezes_training_scale_and_class_direction():
    x = np.array([[0, 1], [0, 1], [2, 1], [2, 1]], float)
    y = np.array([0, 0, 1, 4])
    axis = s.Axis(x, y)
    initial = axis.measure(x, y)
    assert initial == {"zero_shift": 0, "axis_auc": 1, "toward_nonzero": 0}
    changed = axis.measure(x + np.array([2.0, 0]), y)
    assert changed == {"zero_shift": 1, "axis_auc": 1, "toward_nonzero": 1}
    assert axis.measure(x[::-1], y)["axis_auc"] == 0
    assert initial == axis.measure(x, y)
    with pytest.raises(ValueError):
        s.Axis(x * 0, y)


def test_feature_probes_are_eye_swap_invariant():
    y = np.array([0, 1, 4])
    x = np.array([[0.0, 0.0], [1, 1], [2, 2]])
    raw = torch.tensor(np.stack([x + 1, x - 1], axis=1))
    axes = {(name, 0): s.Axis(x, y) for name in s.data.ENCODERS}

    def run(features):
        return s.measure(
            {k: features.flatten(0, 1) for k in s.data.ENCODERS}, y, axes, 0
        )

    assert run(raw) == run(raw.flip(1))
    assert run(raw)["dinov3"]["zero_shift"] == 0
