import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import train_grl as grl


def inputs():
    x = torch.randn(70, 9, generator=torch.Generator().manual_seed(42))
    return (
        {"original": x, "background": x + 0.25, "scale": x * 0.8},
        torch.arange(70) % 5,
        torch.tensor([160, 180, 210, 210, 180]).repeat(14),
    )


@pytest.mark.parametrize("steps", [1, 5])
def test_zero_strength_preserves_grading_path(monkeypatch, steps):
    monkeypatch.setitem(grl.ALTERNATING, "test_zero", ("paired_control", steps))
    views, y, width = inputs()
    simultaneous, h = grl.fit(views, y, width, "paired_control", 10, epochs=2)
    alternating, a = grl.fit(views, y, width, "test_zero", 10, epochs=2)
    assert [row[0] for row in h] == [row[0] for row in a]
    for name, p in simultaneous.named_parameters():
        if not name.startswith("width."):
            torch.testing.assert_close(
                p, alternating.get_parameter(name), atol=0, rtol=0
            )


def test_steps_are_reproducible_distinct_and_part_of_checkpoint_key():
    views, y, width = inputs()

    def run(arm):
        head, history = grl.fit(views, y, width, arm, 10, epochs=2)
        assert np.isfinite(history).all()
        return head(views["original"])

    pred = run("alt5_paired_grl20")
    torch.testing.assert_close(pred, run("alt5_paired_grl20"), rtol=0, atol=0)
    assert not torch.equal(pred, run("alt1_paired_grl20"))
    assert len(grl.ALTERNATING) == 8
    for arm, (base, k) in grl.ALTERNATING.items():
        cfg = grl.metadata(arm, 10, {})
        assert cfg["config"] == {**grl.SETTINGS, "alternating_steps": k}
        assert (cfg["recipe"], cfg["max_strength"]) == grl.EXPERIMENTS[base]
    assert "alternating_steps" not in grl.SETTINGS
