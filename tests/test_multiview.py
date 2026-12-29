import pytest
import torch

from modules.diabetic_retinopathy.training import multiview as mv


def test_joint_head_exchangeability_and_independent_eye_grades():
    x = torch.randn(8, 2, 2, 7)
    model = mv.Grader(7, "joint")
    eye, p = model(x)
    for views in (x, x.flip(2)):
        e, q = model(views.flip(1))
        torch.testing.assert_close(e, eye.flip(1))
        torch.testing.assert_close(p, q)
    changed = x.clone()
    changed[:, 0] += 1
    e, q = model(changed)
    torch.testing.assert_close(e[:, 1], eye[:, 1])
    assert not torch.equal(q, p)
    with pytest.raises(ValueError):
        model(x[:, :, :1])


def test_all_heads_and_training_loss():
    torch.manual_seed(10)
    x = torch.randn(8, 2, 2, 7)
    y = torch.randint(0, 5, (8, 2))
    for arm in mv.ARMS:
        model = mv.Grader(7, arm)
        out = model(x)
        loss = mv.objective(out, y)
        assert torch.isfinite(loss)
        if arm == "joint":
            expected = (mv.ordinal(out[0], y) + mv.ordinal(out[1], y.amax(1))) / 2
            torch.testing.assert_close(loss, expected)
        loss.backward()
        assert all(p.grad.abs().sum() > 0 for p in model.parameters())


def test_reproducible_patient_batches_and_constant_features():
    x = torch.randn(12, 2, 2, 7)
    x[:, :, :, 0] = 1
    mu, scale = mv.normalize(x)
    assert torch.isfinite((x - mu) / scale).all()
    y = torch.randint(0, 5, (len(x), 2))
    first = mv.fit(x, y, "joint", 20, epochs=2)
    second = mv.fit(x, y, "joint", 20, epochs=2)
    torch.testing.assert_close(first(x), second(x), atol=0, rtol=0)
    with pytest.raises(ValueError):
        mv.fit(x, y[:, 0], "view", 10)
