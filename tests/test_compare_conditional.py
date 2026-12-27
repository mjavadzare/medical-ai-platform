import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation.compare_conditional import (
    WithinGrade,
    assess,
    references,
)
from modules.diabetic_retinopathy.evaluation.compare_grl import width_predictions
from modules.diabetic_retinopathy.models.gradient_reversal import AdversarialHead


def test_support_comes_only_from_train_and_grade_alone_is_chance():
    y = np.repeat(np.arange(5), 10)
    tr = np.tile([0] + [1] * 3 + [2] * 6, 5)
    va = np.tile([0] * 6 + [1] + [2] * 3, 5)
    test = WithinGrade(y, tr, y, va, draws=32)
    assert all(s["bins"] == [2, 1] and s["n_val_probe"] == 4 for s in test.support)
    grades = torch.eye(5)[y]
    points, draws = test.score(grades, grades)
    np.testing.assert_allclose(points, 0.5)
    np.testing.assert_allclose(draws, 0.5)
    points, draws = test.score(torch.eye(3)[tr], torch.eye(3)[va])
    np.testing.assert_allclose(points, 1)
    np.testing.assert_allclose(draws, 1)
    with pytest.raises(ValueError, match="absent"):
        WithinGrade(y, tr, y, np.where(va == 1, 0, va))
    with pytest.raises(ValueError, match="training grade"):
        WithinGrade(y, np.zeros_like(tr), y, va)


def test_only_auxiliary_score_uses_grade_routing():
    torch.manual_seed(10)
    head = AdversarialHead(8, 6, grade_conditioned=True)
    data = {"x": torch.randn(30, 8), "width": torch.tensor([160, 180, 190]).repeat(10)}
    with torch.no_grad():
        head.width.bias.copy_(torch.eye(3)[torch.arange(5) % 3].flatten() * 10)
    scores = [
        width_predictions(head, data, data, True, auxiliary_grades=torch.full((30,), k))
        for k in (0, 1)
    ]
    for name in ("hidden_probe", "output_probe"):
        np.testing.assert_array_equal(scores[0][name], scores[1][name])
    assert (scores[0]["adversary"] != scores[1]["adversary"]).all()


def test_matched_comparison_uses_within_grade_probe():
    name = "cond_alt5_paired_grl20"
    refs = references(name)
    assert refs == {
        "pooled": "alt5_paired_grl20",
        "prior": "consistent",
        "zero": "paired_control",
    }
    prior = {"macro_f1": 0.61, "auroc": 0.97, "gray_96": 0.06, "scale": 0.08}
    methods = {k: {"mean": {**prior, "within_hidden": 0.9}} for k in refs.values()}
    methods["consistent"] = {"mean": prior}
    methods[name] = {
        "mean": {**prior, "gray_96": 0.05, "scale": 0.07, "within_hidden": 0.8}
    }
    assert assess(name, methods)["replacement"]
    methods[refs["pooled"]]["mean"]["within_hidden"] = 0.75
    result = assess(name, methods)
    assert not result["replacement"] and not result["passes"]["pooled"]
