import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import mitigation as mit


def test_width_weights_preserve_grade_mass_and_upweight_rare_pairs():
    y = torch.arange(5).repeat_interleave(4)
    widths = torch.tensor([160, 160, 160, 190] + [180, 190, 190, 190] * 4)
    base = mit.sample_weights(y, widths, False)
    weights = mit.sample_weights(y, widths, True)
    assert weights[3] > weights[0]
    for grade in range(5):
        torch.testing.assert_close(weights[y == grade].sum(), base[y == grade].sum())
    with pytest.raises(ValueError, match="five"):
        mit.sample_weights(y[:-4], widths[:-4], False)


def test_heads_reproducible_and_baseline_independent_of_counterfactuals():
    torch.set_num_threads(1)
    y = torch.arange(5).repeat(15)
    x = torch.eye(5)[y]
    views = {"original": x, "background": x + 1, "scale": x * 0.5}
    width = torch.arange(len(y)) + 140
    baseline, losses = mit.fit({"original": x}, y, width, "baseline", 10, epochs=4)
    assert losses[0] > losses[-1]
    for arm in mit.ARMS:
        model, history = mit.fit(views, y, width, arm, 10, epochs=4)
        assert np.isfinite(history).all()
        if arm == "baseline":
            torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)
    assert mit.partner("consistent", 0) == "background"
    assert mit.partner("consistent", 1) == "scale"
    assert mit.consistency(x, x + 1).item() == 0
    assert mit.consistency(x, x * 2) > 0


def test_perfect_metrics_and_missing_width_bin():
    y = np.arange(5)
    result = mit.clean_metrics(y, np.eye(5), torch.tensor([169, 170, 189, 180, 180]))
    assert result["macro_f1"] == result["qwk"] == result["auroc"] == 1
    assert result["ece"] == result["brier"] == 0
    assert result["width"]["ge190"]["auroc"] is None
    assert result["width"]["lt170"]["n"] == 1
    assert result["width"]["170_189"]["n"] == 4
