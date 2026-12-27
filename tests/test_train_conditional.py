import pytest
import torch

from modules.diabetic_retinopathy.training import train_grl as grl


def test_only_conditioning_changes_in_each_matched_pair():
    assert len(grl.CONDITIONAL) == 8
    for arm, pooled in grl.CONDITIONAL.items():
        recipe, strength, cfg = grl.setting(arm)
        old_recipe, old_strength, old_cfg = grl.setting(pooled)
        assert (recipe, strength) == (old_recipe, old_strength)
        assert cfg == {**old_cfg, "width_condition": "source_grade"}
        assert grl.report_directory(arm) == grl.CONDITIONAL_DIR
        assert grl.report_directory(pooled) != grl.CONDITIONAL_DIR


@pytest.mark.parametrize("pooled", ["paired_control", "alt5_control"])
def test_grade_weights_identical_at_zero_strength(monkeypatch, pooled):
    monkeypatch.setitem(grl.ALTERNATING, "alt5_control", ("paired_control", 5))
    monkeypatch.setitem(grl.CONDITIONAL, "conditional_zero", pooled)
    x = torch.randn(70, 12, generator=torch.Generator().manual_seed(10))
    data = (
        {"original": x, "background": x + 1, "scale": x * 0.5},
        torch.arange(70) % 5,
        torch.tensor([160, 180, 200, 200, 200]).repeat(14),
    )
    control, _ = grl.fit(*data, pooled, 10, epochs=2)
    model, _ = grl.fit(*data, "conditional_zero", 10, epochs=2)
    for key, param in control.named_parameters():
        if not key.startswith("width."):
            torch.testing.assert_close(param, model.get_parameter(key), rtol=0, atol=0)


def test_conditional_checkpoint_cannot_replay_as_pooled(tmp_path, monkeypatch):
    monkeypatch.setattr(grl, "WORK", tmp_path)
    key = {"split_sha256": "train"}
    arm = "cond_paired_grl05"
    model = grl.AdversarialHead(grade_conditioned=True)
    saved = {"metadata": grl.metadata(arm, 10, key), "head": model.state_dict()}
    torch.save(saved, tmp_path / f"{arm}_10.pt")
    torch.save(saved, tmp_path / "paired_grl05_10.pt")
    assert grl.load_grl(arm, 10, key).width.out_features == 15
    with pytest.raises(ValueError, match="Mismatched"):
        grl.load_grl("paired_grl05", 10, key)
