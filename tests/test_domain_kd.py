import pytest
import torch

from modules.diabetic_retinopathy.training import domain_kd as kd


def test_probability_consensus_and_label_only_arm():
    z = torch.randn(6, 4, 3, 5, requires_grad=True)
    y = torch.randint(0, 5, (6, 2))
    soft, prob = kd.targets(z, "combined", y)
    assert not soft.requires_grad and not prob.requires_grad
    torch.testing.assert_close(soft, (z / 2).softmax(-1).mean(1))
    torch.testing.assert_close(prob, z.softmax(-1).mean(1))
    torch.testing.assert_close(kd.targets(z, "clean_soft", y)[1], z[:, 0].softmax(-1))
    empty, hard = kd.targets(z, "hard_ordinal", y)
    assert empty is None
    assert torch.equal(hard.argmax(2)[:, 2], y.amax(1))
    with pytest.raises(ValueError):
        kd.targets(z, "unknown", y)


def test_boundary_weights_and_similarity():
    p = torch.eye(5)
    torch.testing.assert_close(
        kd.threshold_loss(p[1:], p[:-1]), torch.tensor([2.0, 1.0, 2.0, 1.0]) / 6
    )
    features = torch.randn(6, 9)
    torch.testing.assert_close(
        kd.similarity(features), kd.similarity(features.flip(1) * 2 + 1)
    )


def test_combined_distillation_has_all_gradients_and_no_teacher_gradients():
    torch.manual_seed(0)
    x = torch.randn(8, 2, 2, 5)
    y = torch.randint(0, 5, (8, 2))
    z = torch.randn(8, 4, 3, 5, requires_grad=True)
    h = torch.randn(8, 9, requires_grad=True)
    aug = torch.randn(3, *x.shape)

    def fit(arm):
        return kd.fit(x, aug, y, z, h, arm, 10, epochs=2)(x)[1]

    results = [fit(arm) for arm in kd.ARMS]
    assert torch.isfinite(torch.stack(results)).all()
    assert torch.stack(results).unique(dim=0).size(0) == 7
    torch.testing.assert_close(results[-1], fit("combined"), atol=0, rtol=0)
    assert h.grad is None and z.grad is None
    with pytest.raises(ValueError):
        kd.fit(x, aug, y, z[1:], h, "combined", 10, epochs=1)


def test_perfect_teacher_match_eliminates_output_loss():
    z = torch.randn(8, 3, 5)
    soft, prob = kd.targets(z[:, None], "combined", None)
    loss = kd.output_loss((z[:, :2], z[:, 2]), "combined", soft, prob)
    assert loss.abs() < 1e-6
