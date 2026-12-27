import numpy as np
import pytest
import torch
from sklearn.metrics import balanced_accuracy_score

from modules.diabetic_retinopathy.evaluation import compare_grl as comparison


def test_width_probe_and_stratified_bootstrap_scores():
    y = np.array([0, 0, 1, 2, 2, 2, 2])
    x = torch.eye(3)[y]
    indices = np.array([[0, 1, 2, 3, 4, 5, 6], [0, 0, 2, 3, 3, 3, 4]])
    guess = comparison.probe(x, y, x)
    np.testing.assert_array_equal(guess, y)
    guess[3] = 1
    draws = comparison.balanced_accuracy(y, guess, indices)
    np.testing.assert_allclose(
        draws, [balanced_accuracy_score(y[i], guess[i]) for i in indices]
    )
    with pytest.raises(ValueError, match="Missing width"):
        comparison.balanced_accuracy(y, guess, np.array([[1, 1, 2]]))


def test_output_probe_invariant_to_common_shift():
    torch.manual_seed(10)
    model = torch.nn.Linear(8, 5)
    data = {"x": torch.randn(30, 8), "width": torch.tensor([160, 180, 190]).repeat(10)}
    before = comparison.width_predictions(model, data, data, False)
    assert set(before) == {"output_probe"}
    with torch.no_grad():
        model.bias.add_(2)
    after = comparison.width_predictions(model, data, data, False)
    np.testing.assert_array_equal(before["output_probe"], after["output_probe"])


def test_screen_requires_decoding_and_both_interventions():
    control = {
        "macro_f1": 0.61,
        "auroc": 0.96,
        "gray_96": 0.1,
        "scale": 0.08,
        "hidden_probe": 0.7,
    }
    prior = {**control, "scale": 0.06}
    good = {**control, "gray_96": 0.08, "scale": 0.05, "hidden_probe": 0.6}
    assert comparison.screen(good, control, prior) == {
        "beats_control": True,
        "replacement": True,
    }
    assert comparison.screen({**good, "scale": 0.07}, control, prior) == {
        "beats_control": True,
        "replacement": False,
    }
    for update in ({"hidden_probe": 0.7}, {"macro_f1": 0.56}, {"gray_96": 0.11}):
        assert not comparison.screen({**good, **update}, control, prior)[
            "beats_control"
        ]
