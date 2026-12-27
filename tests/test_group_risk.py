import pytest
import torch

from modules.diabetic_retinopathy.training.group_risk import GroupRisk, group_ids


def test_support_and_boundary():
    y = torch.arange(5).repeat_interleave(2)
    w = torch.tensor([189, 190] * 5)
    torch.testing.assert_close(group_ids(y, w), torch.arange(10))
    with pytest.raises(ValueError, match="ten"):
        GroupRisk(group_ids(y, w)[:-1], 0.05)
    with pytest.raises(ValueError):
        group_ids(y, w * 2)
    with pytest.raises(ValueError):
        GroupRisk(group_ids(y, w), -0.1)


def test_equal_mass_derives_correct_gradient_despite_rare_groups():
    groups = torch.tensor([*range(10), 0, 0, 1])
    risk = GroupRisk(groups, 0.0)
    losses = torch.arange(13, dtype=torch.float, requires_grad=True)
    weights = risk.weights()
    objective = (losses * weights).mean()
    direct = torch.stack([losses[groups == g].mean() for g in range(10)]).mean()
    torch.testing.assert_close(objective, direct)
    torch.testing.assert_close(
        torch.autograd.grad(objective, losses)[0],
        torch.autograd.grad(direct, losses)[0],
    )
    risk.update(losses)
    torch.testing.assert_close(risk.weights(), weights)


def test_multiplicative_dual_step_is_detached_and_stable():
    groups = torch.tensor([*range(10), 2])
    risk = GroupRisk(groups, 0.2)
    losses = torch.tensor(
        [1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0], requires_grad=True
    )
    r = risk.update(losses)
    assert r[2] == 3 and not r.requires_grad and not risk.mass.requires_grad
    assert risk.mass[2] / risk.mass[0] == pytest.approx(
        torch.exp(torch.tensor(0.4)).item()
    )
    risk.update(losses)
    torch.testing.assert_close(risk.mass, torch.softmax(0.4 * r, dim=0))
    risk.update(losses * 1e5)
    assert torch.isfinite(
        risk.mass
    ).all() and risk.weights().mean().item() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        risk.update(losses[:-1])
    with pytest.raises(ValueError):
        risk.update(losses * float("nan"))
