import pytest
import torch

from modules.diabetic_retinopathy.training import train_foundation as f


def test_scaling_is_fit_on_training_originals_and_reused():
    x = torch.arange(20).reshape(5, 4).float()
    stats = f.scaling(x)
    views = f.transform({"original": x, "scale": x + 2}, stats)
    torch.testing.assert_close(views["original"].mean(0), torch.zeros(4))
    torch.testing.assert_close(
        views["original"].square().sum(1).mean(), torch.tensor(100.0)
    )
    torch.testing.assert_close(
        views["scale"] - views["original"], torch.ones_like(x) * 2 * stats[1]
    )
    assert f.transform(views, None) is views
    with pytest.raises(ValueError):
        f.scaling(torch.ones_like(x))


@pytest.mark.parametrize("arm", f.arms("dinov2_cls"))
def test_frozen_head_recipes_and_identity(arm, monkeypatch, tmp_path):
    monkeypatch.setattr(f, "CACHE", tmp_path)
    torch.set_num_threads(1)
    y = torch.arange(65) % 5
    widths = 150 + torch.arange(len(y))
    x = torch.eye(5)[y]
    views = {"original": x, "background": x + 0.01, "scale": x * 0.91}
    stats = f.scaling(x) if arm == f.SCALED else None
    train = f.transform(views, stats)
    head, history = f.fit(arm, train, y, widths, 10, epochs=2)
    assert len(history) == 2 and torch.isfinite(head(x)).all()
    key = {"split": "train"}
    state = {
        "spec": f.spec("dinov2_cls", arm, key),
        "head": head.state_dict(),
        "seed": 10,
        "scaling": stats,
    }
    path = f.checkpoint("dinov2_cls", arm, 10)
    torch.save(state, path)
    loaded, _ = f.restore("dinov2_cls", arm, 10, key, x)
    torch.testing.assert_close(loaded(x), head(x))
    if stats is not None:
        with pytest.raises(ValueError, match="scaling"):
            f.restore("dinov2_cls", arm, 10, key, x + 2)
    state["spec"]["readout"] = "dinov2_patch"
    torch.save(state, path)
    with pytest.raises(ValueError, match="checkpoint"):
        f.restore("dinov2_cls", arm, 10, key, x)


def test_only_resnet_scale_control_needs_training():
    assert len(f.CONTROLS) == 6
    assert sum(len(f.arms(r)) for r in f.READOUTS) == 36
    with pytest.raises(ValueError):
        f.spec("resnet50", "consistent", {})
