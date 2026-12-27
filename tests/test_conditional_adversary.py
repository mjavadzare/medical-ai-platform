import pytest
import torch

from modules.diabetic_retinopathy.models.gradient_reversal import (
    AdversarialHead,
    route_width,
)
from modules.diabetic_retinopathy.training.adversary_steps import (
    alternating_logits,
    optimizers,
)


def test_only_matching_block_receives_gradient():
    scores = torch.arange(45.0).reshape(3, 15).requires_grad_()
    grades = torch.tensor([4, 0, 2])
    selected = route_width(scores, grades)
    torch.testing.assert_close(
        selected,
        torch.tensor([[12.0, 13.0, 14.0], [15.0, 16.0, 17.0], [36.0, 37.0, 38.0]]),
    )
    selected.sum().backward()
    assert scores.grad.sum() == 9
    assert torch.equal(scores.grad.reshape(3, 5, 3).sum(2).argmax(1), grades)
    with pytest.raises(ValueError):
        route_width(scores)
    with pytest.raises(ValueError):
        route_width(scores[:, :3], grades)


def test_initial_parameters_match_and_grading_never_needs_labels():
    torch.manual_seed(20)
    pooled = AdversarialHead(8, 6)
    torch.manual_seed(20)
    model = AdversarialHead(8, 6, grade_conditioned=True)
    x = torch.randn(10, 8)
    grade = torch.arange(5)
    torch.testing.assert_close(model(x), pooled(x), rtol=0, atol=0)
    _, w = model.paired_logits(x, 0.2, grades=grade)
    torch.testing.assert_close(w, pooled.paired_logits(x, 0.2)[1])
    with torch.no_grad():
        model.width.bias.add_(torch.arange(15))
    a, b = model.paired_logits(x, 0.2, grades=grade.flip(0))
    torch.testing.assert_close(a, model(x))
    assert not torch.equal(w, b)


def test_conditional_alternation_uses_updated_grade_blocks():
    torch.manual_seed(1)
    model = AdversarialHead(8, 6, grade_conditioned=True)
    x = torch.randn(10, 8, requires_grad=True)
    grades = torch.arange(5)
    _, opt = optimizers(model, 0.003, 0.01)
    _, logits = alternating_logits(
        model, x, grades % 3, torch.ones(3), 0.2, opt, 5, grades=grades
    )
    reference = route_width(model.width(model.project(x)[:5]), grades)
    torch.testing.assert_close(logits, reference)
    dx = torch.autograd.grad(reference.sum(), x)[0]
    logits.sum().backward()
    torch.testing.assert_close(x.grad, -0.2 * dx)
    assert model.width.weight.grad is None and model.grade.weight.grad is None
