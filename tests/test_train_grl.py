import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import train_grl as grl


def test_balanced_domain_weights_and_warmup():
    bins = torch.tensor([0, 1, 1, 2, 2, 2])
    weight = grl.domain_weights(bins)
    torch.testing.assert_close(weight * torch.bincount(bins), torch.full((3,), 2.0))
    with pytest.raises(ValueError):
        grl.domain_weights(bins[:3])
    assert grl.coefficient(0.0, 15) == 0.0
    assert grl.coefficient(0.2, 0) == pytest.approx(0.02)
    assert grl.coefficient(0.2, 9) == grl.coefficient(0.2, 29) == 0.2


def test_reversal_changes_projection_without_changing_first_adversary_step():
    x = torch.randn(30, 8, generator=torch.Generator().manual_seed(12))
    views = {"original": x, "background": x + 1, "scale": x * 0.7}
    y = torch.arange(5).repeat(6)
    width = torch.tensor([160, 180, 200]).repeat(10)
    control, _ = grl.fit(views, y, width, "plain_control", 10, epochs=1)
    adversarial, _ = grl.fit(views, y, width, "plain_grl20", 10, epochs=1)
    torch.testing.assert_close(control.width.weight, adversarial.width.weight)
    torch.testing.assert_close(control.grade.weight, adversarial.grade.weight)
    assert not torch.equal(control.project[0].weight, adversarial.project[0].weight)
    first, h = grl.fit(views, y, width, "paired_grl05", 10, epochs=3)
    second, _ = grl.fit(views, y, width, "paired_grl05", 10, epochs=3)
    torch.testing.assert_close(first(x), second(x), rtol=0, atol=0)
    assert np.isfinite(h).all()


def test_checkpoint_cannot_cross_arms_or_manifests(tmp_path, monkeypatch):
    monkeypatch.setattr(grl, "WORK", tmp_path)
    key = {"split_sha256": "train"}
    path = tmp_path / "plain_control_10.pt"
    torch.save(
        {
            "metadata": grl.metadata("plain_control", 10, key),
            "head": grl.AdversarialHead().state_dict(),
        },
        path,
    )
    assert not grl.load_grl("plain_control", 10, key).training
    with pytest.raises(ValueError, match="Mismatched"):
        grl.load_grl("plain_control", 10, {})
    torch.save({"metadata": grl.metadata("plain_grl20", 10, key)}, path)
    with pytest.raises(ValueError, match="Mismatched"):
        grl.load_grl("plain_control", 10, key)
