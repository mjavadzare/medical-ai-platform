import pytest
import torch
import torch.nn.functional as F

from modules.diabetic_retinopathy.training.ordinal import (
    OBJECTIVES,
    make_head,
    tail_logits,
    view_losses,
)


@pytest.mark.parametrize("objective", ("ce", *OBJECTIVES))
def test_objective_gradients_and_distribution(objective):
    torch.manual_seed(7)
    x, y = torch.randn(5, 8), torch.arange(5)
    head = make_head(8, objective)
    losses, logits = view_losses(head, x, y, objective)
    assert losses.shape == (5,) and (losses >= 0).all()
    assert logits.shape == (5, 5)
    losses.mean().backward()
    for param in head.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    if objective in ("coral", "corn"):
        survival = head.ranks(x).sigmoid()
        if objective == "corn":
            survival = survival.cumprod(1)
        assert (survival.diff(dim=1) <= 0).all()
        p = logits.exp()
        torch.testing.assert_close(p.sum(1), torch.ones(5))
        torch.testing.assert_close(p[:, 1:].flip(1).cumsum(1).flip(1), survival)
        saturated = head(x * 10000)
        assert torch.isfinite(saturated).all()
        torch.testing.assert_close(saturated.exp().sum(1), torch.ones(5))


def test_corn_only_observes_eligible_decisions():
    head = make_head(3, "corn")
    x, y = torch.eye(3), torch.tensor([0, 2, 4])
    logits = head.ranks(x)
    expected = (
        F.softplus(logits[0, 0])
        + F.softplus(-logits[1, :2]).sum()
        + F.softplus(logits[1, 2])
        + F.softplus(-logits[2]).sum()
    ) / 8
    loss, _ = view_losses(head, x, y, "corn")
    torch.testing.assert_close(loss.mean(), expected)
    loss.mean().backward()
    assert torch.count_nonzero(head.ranks.weight.grad[1:, 0]) == 0
    assert head.ranks.weight.grad[3, 1] == 0


def test_joint_uses_shared_tail_probabilities_and_correct_boundary():
    x = torch.randn(5, 5)
    y = torch.arange(5)
    tail = x.softmax(1)[:, 1:].flip(1).cumsum(1).flip(1)
    torch.testing.assert_close(tail_logits(x).sigmoid(), tail)
    target = (y[:, None] >= torch.arange(1, 5)).float()
    ce = F.cross_entropy(x, y, reduction="none")
    binary = F.binary_cross_entropy(tail, target, reduction="none")
    for name, extra in {
        "severity": binary[:, 2],
        "ordinal": binary.mean(1),
        "joint": binary.mean(1) + binary[:, 2],
    }.items():
        loss, _ = view_losses(torch.nn.Identity(), x, y, name)
        torch.testing.assert_close(loss, ce + extra)


def test_grade_cost_and_cdf_penalize_distant_errors():
    logits = torch.tensor([[100.0, 0, 0, 0, 0]]).repeat(3, 1)
    y = torch.tensor([0, 1, 4])
    head = torch.nn.Identity()
    cdf, _ = view_losses(head, logits, y, "cdf2")
    cost, _ = view_losses(head, logits, y, "cost")
    torch.testing.assert_close(cdf, torch.tensor([0.0, 1.0, 4.0]))
    torch.testing.assert_close(cost, torch.tensor([0.0, 100.25, 102.0]))
