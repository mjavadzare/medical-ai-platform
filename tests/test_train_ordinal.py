import pytest
import torch

from modules.diabetic_retinopathy.training import mitigation, train_ordinal
from modules.diabetic_retinopathy.training.ordinal import OBJECTIVES, make_head


@pytest.mark.parametrize("recipe", ("baseline", "consistent"))
def test_ce_reproduces_previous_training(recipe):
    torch.manual_seed(30)
    views = {v: torch.randn(71, 8) for v in ("original", "background", "scale")}
    y = torch.arange(71) % 5
    widths = torch.arange(71) + 140
    old, history = mitigation.fit(views, y, widths, recipe, 10, epochs=2)
    new, trace = train_ordinal.fit(views, y, widths, recipe, "ce", 10, epochs=2)
    assert history == trace
    assert torch.equal(old(views["original"]), new(views["original"]))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_paired_optimizer_runs(objective):
    views = {v: torch.randn(10, 6) for v in ("original", "background", "scale")}
    y = torch.arange(10) % 5
    head, losses = train_ordinal.fit(
        views, y, y + 170, "consistent", objective, 10, epochs=2
    )
    assert len(losses) == 2
    assert torch.isfinite(head(views["original"])).all()


def test_checkpoint_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(train_ordinal, "WORK", tmp_path)
    arm = "ord_plain_coral"
    head = make_head(2048, "coral")
    torch.save(
        {
            "arm": arm,
            "seed": 10,
            "head": head.state_dict(),
            "train_key": {"split": "train"},
            "config": train_ordinal.spec(arm),
        },
        tmp_path / f"{arm}_10.pt",
    )
    restored = train_ordinal.load_ordinal(arm, 10, {"split": "train"})
    x = torch.randn(2, 2048)
    torch.testing.assert_close(head(x), restored(x))
    with pytest.raises(ValueError, match="checkpoint"):
        train_ordinal.load_ordinal(arm, 10, {"split": "val"})
