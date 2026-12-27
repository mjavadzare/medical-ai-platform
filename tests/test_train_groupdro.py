import pytest
import torch
from torch.nn import functional as F

from modules.diabetic_retinopathy.training import train_groupdro as dro


def inputs():
    x = torch.randn(70, 10, generator=torch.Generator().manual_seed(122))
    return (
        {"original": x, "background": x + 0.1, "scale": x * 0.7},
        torch.arange(5).repeat_interleave(2).repeat(7),
        torch.tensor([189, 190] * 35),
    )


def test_loss_uses_both_views_and_one_original_label():
    _, y, _ = inputs()
    x = torch.randn(140, 5)
    expected = sum(F.cross_entropy(v, y, reduction="none") for v in x.chunk(2)) / 2
    torch.testing.assert_close(dro.source_losses(x, y), expected)


@pytest.mark.parametrize("recipe", ["plain", "paired"])
def test_first_epoch_matches_control_and_updates_only_affect_next_epoch(recipe):
    views, y, w = inputs()
    fixed = f"dro_{recipe}_fixed"
    adaptive = f"dro_{recipe}_20"
    initial, _ = dro.fit(views, y, w, fixed, 10, epochs=1)
    dynamic, _ = dro.fit(views, y, w, adaptive, 10, epochs=1)
    torch.testing.assert_close(initial.weight, dynamic.weight, atol=0, rtol=0)
    model, history = dro.fit(views, y, w, adaptive, 10, epochs=3)
    other, trace = dro.fit(views, y, w, fixed, 10, epochs=3)
    duplicate, repeat = dro.fit(views, y, w, adaptive, 10, epochs=3)
    assert repeat == history
    torch.testing.assert_close(model.weight, duplicate.weight, atol=0, rtol=0)
    assert not torch.equal(model.weight, other.weight)
    assert trace[0][2:12] == trace[-1][2:12]
    assert history[0][2:12] != history[-1][2:12]
    torch.testing.assert_close(
        torch.tensor(history[1][2:12]),
        torch.softmax(0.2 * torch.tensor(history[0][12:]), dim=0),
    )


def test_checkpoint_rejects_a_different_step_size(tmp_path, monkeypatch):
    monkeypatch.setattr(dro, "WORK", tmp_path)
    arm = "dro_plain_20"
    torch.save(
        {
            "train_key": {},
            "config": dro.spec("dro_plain_fixed"),
            "arm": arm,
            "seed": 10,
        },
        tmp_path / f"{arm}_10.pt",
    )
    with pytest.raises(ValueError, match="GroupDRO"):
        dro.load_dro(arm, 10, {})
