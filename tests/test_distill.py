import pytest
import torch

from modules.diabetic_retinopathy.training import distill


def test_targets_average_probabilities_and_detach():
    z = torch.randn(5, 20, 5, requires_grad=True)
    p, s, u = distill.targets(z)
    torch.testing.assert_close(p, z.softmax(-1).mean(0))
    torch.testing.assert_close(s, (z / 2).softmax(-1).mean(0))
    torch.testing.assert_close(u, 1 - p.max(1).values)
    assert not any(v.requires_grad for v in (p, s, u))


def test_seeds_and_loss_controls():
    x = torch.randn(30, 8)
    teacher = torch.randn(30, 10)
    y = torch.arange(30) % 5
    z = torch.randn(5, 30, 5)

    def fit(arm, logits=z):
        return distill.fit(arm, 10, x, y, teacher, logits, epochs=2)(x)

    hard = fit("hard")
    torch.testing.assert_close(hard[0], fit("hard", -z)[0], rtol=0, atol=0)
    soft = fit("soft")
    assert not torch.equal(soft[0], hard[0])
    structure = fit("structure")
    assert not torch.equal(soft[0], structure[0])
    full = fit("uncertainty")
    assert not torch.equal(full[0], structure[0])
    torch.testing.assert_close(full[1], fit("uncertainty")[1], rtol=0, atol=0)
    with pytest.raises(ValueError):
        fit("soft", z[:, :20])
