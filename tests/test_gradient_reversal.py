import pytest
import torch

from modules.diabetic_retinopathy.models.gradient_reversal import (
    AdversarialHead,
    GradientReversal,
)


@pytest.mark.parametrize("strength", [0.0, 0.05, 0.2])
def test_only_feature_gradients_are_reversed(strength):
    x = torch.tensor([[2.0, -1.0], [3.0, 4.0]], requires_grad=True)
    w = torch.tensor([[1.0], [2.0]], requires_grad=True)
    z = GradientReversal.apply(x, strength)
    torch.testing.assert_close(z, x)
    dx, dw = torch.autograd.grad((z @ w).sum(), (x, w))
    torch.testing.assert_close(dx, -strength * w.T.expand_as(x))
    torch.testing.assert_close(dw, x.sum(0)[:, None])


def test_domain_loss_routed_only_to_originals_and_projection():
    torch.manual_seed(10)
    model = AdversarialHead(7, 8)
    x = torch.randn(10, 7, requires_grad=True)
    grades, width = model.paired_logits(x, 0.2)
    torch.testing.assert_close(grades, model(x))
    assert width.shape == (5, 3)
    width.square().sum().backward()
    assert model.grade.weight.grad is None
    assert model.width.weight.grad.norm() > 0
    assert model.project[0].weight.grad.norm() > 0
    assert x.grad[:5].norm() > 0 and x.grad[5:].norm() == 0
    model.zero_grad(set_to_none=True)
    model.paired_logits(x, 0.0)[1].square().sum().backward()
    assert model.project[0].weight.grad.norm() == 0
    assert model.width.weight.grad.norm() > 0
    with pytest.raises(ValueError):
        model.paired_logits(x[:5], 0.2)
