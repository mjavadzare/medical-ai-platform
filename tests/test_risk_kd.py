import pytest
import torch

from modules.diabetic_retinopathy.training import risk_kd as r


def test_boundary_and_multiplier_update():
    z = torch.tensor([[1.0, 0, 0, 1, 0], [0, 0, 0, 0, 2], [3, 0, 0, 0, 2]])
    assert torch.equal(r.severe(z) > 0.5, z.argmax(1) >= 3)
    dual = torch.tensor([0.1, 0.1])
    risks = torch.tensor([0.5, 0.25])
    limits = torch.tensor([0.25, 0.5])
    torch.testing.assert_close(
        r.update(dual, risks, limits, "joint"), torch.tensor([1.35, 0.0])
    )
    assert r.update(dual, risks, limits, "fixed").tolist() == [1, 0]
    assert r.update(dual * 100, risks, limits, "overcall").tolist() == [10, 0]


def example(arm):
    torch.manual_seed(0)
    x = torch.randn(8, 2, 2, 4)
    aug = torch.randn(3, *x.shape)
    y = torch.tensor([[0, 1]] * 6 + [[3, 0], [4, 0]])
    ref = r.mv.Grader(4, "joint")
    return r.Constraint(x, aug, y, ref, arm), ref, x, aug, y


def test_risk_quadrature_and_pure_batches():
    risk, ref, x, aug, y = example("joint")
    p = sum(
        w * r.severe(ref(v)[1])
        for w, v in [(1 / 2, x), (1 / 3, aug[1]), (1 / 6, aug[0])]
    )
    expected = torch.stack([p[:6].mean(), 1 - p[6:].mean()])
    torch.testing.assert_close(risk.reference, expected)
    with pytest.raises(ValueError):
        r.Constraint(x, aug, y * 0, ref, "joint")
    with pytest.raises(ValueError):
        risk.epoch_end(ref, 2)
    for e in range(1, 11):
        risk.epoch_end(ref, e)
    assert all(s["multipliers"] == [0.0, 0.0] for s in risk.trace)
    assert risk.dual[0] > 0
    risk.dual = torch.ones(2)

    def loss(i):
        return risk.penalty(i, (ref(x[i]), ref(x[i])))

    value = loss(slice(None))
    torch.testing.assert_close(
        value, 0.75 * loss(slice(0, 6)) + 0.25 * loss(slice(6, 8))
    )
    value.backward()
    assert ref.patient.weight.grad.isfinite().all()


def test_warmup_matches_baseline_and_brier_adds_binary_score():
    risk, ref, x, aug, y = example("brier")
    args = (x, aug, y, torch.randn(8, 4, 3, 5), torch.randn(8, 9), "combined", 10)
    baseline = r.kd.fit(*args, epochs=2)
    student = r.kd.fit(*args, epochs=2, constraint=risk)
    torch.testing.assert_close(student(x), baseline(x), atol=0, rtol=0)
    for e in range(3, 11):
        risk.epoch_end(ref, e)
    risk.dual.zero_()
    out = ref(x)
    score = out[1].softmax(-1)[:, 3:].sum(1)
    torch.testing.assert_close(
        risk.penalty(slice(None), (out, out)),
        (score - risk.high.float()).square().mean(),
    )
