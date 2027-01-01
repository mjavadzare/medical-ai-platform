import pytest
import torch

from modules.diabetic_retinopathy.training import joint_fusion as model
from modules.diabetic_retinopathy.training import train_joint as study


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_field_order():
    x = torch.arange(12).reshape(3, 2, 2, 1)
    out = study.field_major(x)
    assert torch.equal(out[:3], x[:, :, 0])
    assert torch.equal(out[3:], x[:, :, 1])


@pytest.mark.parametrize("arm", model.ARMS)
def test_joint_gradients(arm):
    torch.manual_seed(7)
    net = model.Fusion(arm)
    x, emb = torch.rand(6, 2, 64, 25), torch.randn(6, 2, 384)
    net.normalize(emb[:3])
    out = net(x, emb)
    torch.testing.assert_close(net.center, emb[:3].mean(1).mean(0))
    torch.testing.assert_close(net(x.flip(1), emb.flip(1))["logit"], out["logit"])
    loss = model.objective(net, out, torch.arange(3) > 1)
    loss.backward()
    for layer in (net.segment.local[0], net.adapter[0], net.global_head, net.local[0]):
        assert layer.weight.grad.norm() > 0
    if net.dynamic:
        assert net.gate[0].weight.grad.norm() > 0
    else:
        torch.testing.assert_close(out["logit"], (out["local"] + out["global"]) / 2)
        assert net.gate[0].weight.grad is None


def test_paired_penalties():
    net = model.Fusion("joint")
    x, emb = torch.rand(2, 2, 64, 25), torch.randn(2, 2, 384)
    out = net(x, emb)
    assert all(v > 0 for v in model.penalties(out).values())
    same = net(x[[0, 0]], emb[[0, 0]])
    assert all(abs(v) < 1e-6 for v in model.penalties(same).values())
    with pytest.raises(ValueError, match="Missing"):
        model.penalties(net(x[:1], emb[:1]))
    with pytest.raises(ValueError, match="paired"):
        net(x, emb[:1])


def test_fit_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(study.data, "CACHE", tmp_path)
    torch.manual_seed(10)
    x, emb = torch.rand(20, 2, 64, 25), torch.randn(20, 2, 384)
    masks = {"x": x[:, 0], "y": torch.rand(20, 64, 4) > 0.8}
    initial = model.Fusion("joint").segment.state_dict()
    args = (
        (x, emb, x * 0.9, emb * 0.95),
        torch.arange(10).repeat(2) % 5,
        torch.arange(5).repeat(4),
        initial,
        masks,
    )
    fit = model.fit
    monkeypatch.setattr(model, "fit", lambda *a: fit(*a, steps=1))
    key = ({}, "joint", 10)
    net, held, hashes = study.crossfit(key, *args)
    assert held.shape == (20,) and held.isfinite().all()
    assert study.crossfit(key, *args)[2] == hashes
    torch.testing.assert_close(net.center, emb.mean(1).mean(0))
    with pytest.raises(ValueError, match="Changed"):
        study.crossfit(({"new": 1}, "joint", 10), *args)
    with pytest.raises(ValueError, match="Invalid patient"):
        study.crossfit(
            ({}, "joint", 20), args[0], args[1], torch.arange(20), initial, masks
        )
