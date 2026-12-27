import pytest
import torch

from modules.diabetic_retinopathy.models.gradient_reversal import AdversarialHead
from modules.diabetic_retinopathy.training.adversary_steps import (
    alternating_logits,
    optimizers,
    update_adversary,
    width_loss,
)


@pytest.mark.parametrize("steps", [1, 5])
def test_separate_steps_and_fresh_gradients(steps):
    torch.manual_seed(10)
    head = AdversarialHead(8, 6)
    x = torch.randn(16, 8, requires_grad=True)
    targets = torch.arange(8) % 3
    weights = torch.ones(3)
    task, domain = optimizers(head, 0.003, 0.01)
    before = {k: p.detach().clone() for k, p in head.named_parameters()}
    grade, logits = alternating_logits(head, x, targets, weights, 0.2, domain, steps)
    assert x.grad is None and not task.state
    for name, p in head.named_parameters():
        assert p.grad is None
        assert torch.equal(before[name], p) != name.startswith("width.")
    assert domain.state[head.width.weight]["step"] == steps
    current = head.width.weight.detach().clone()
    reference = head.width(head.project(x)[:8])
    torch.testing.assert_close(logits, reference)
    dx = torch.autograd.grad(width_loss(reference, targets, weights), x)[0]
    width_loss(logits, targets, weights).backward(retain_graph=True)
    torch.testing.assert_close(x.grad, -0.2 * dx)
    assert x.grad[:8].norm() > 0 and x.grad[8:].norm() == 0
    grade.square().mean().backward()
    assert all(p.grad is None for p in head.width.parameters())
    task.step()
    assert task.state[head.grade.weight]["step"] == 1
    torch.testing.assert_close(head.width.weight, current, rtol=0, atol=0)
    assert not torch.equal(before["project.0.weight"], head.project[0].weight)


def test_domain_only_steps_do_not_consume_projection_graph():
    torch.manual_seed(7)
    head = AdversarialHead(8, 6)
    z = head.project(torch.randn(10, 8))
    _, opt = optimizers(head, 0.003, 0.01)
    y = torch.arange(10) % 3
    with pytest.raises(ValueError):
        update_adversary(head.width, opt, z, y, torch.ones(3), 0)
    update_adversary(head.width, opt, z, y, torch.ones(3), 5)
    assert all(p.grad is None for p in head.parameters())
    z.sum().backward()
    assert head.project[0].weight.grad.norm() > 0
