import math

import pytest
import torch

from modules.diabetic_retinopathy.training import train_robust as study


def test_paired_schedule_balances_every_patient():
    banks = torch.arange(3 * 11).reshape(3, 11)
    ids = torch.tensor([8, 5, 6, 10])
    for arm in ("mixture", "consistent"):
        rows = torch.stack([study.select(banks, arm, i, ids) for i in range(30)])
        assert torch.equal(rows % 11, ids.expand_as(rows))
        for j in range(3):
            assert ((rows // 11 == j).sum(0) == 10).all()
    for i, arm in enumerate(study.banks.FAMILIES):
        assert torch.equal(study.select(banks, arm, 4, ids), banks[i, ids])


def test_divergence_is_symmetric_and_has_two_gradient_paths():
    a = torch.tensor([[0.0, 4.0, 2.0], [1e4, -1e4, 0.0]], requires_grad=True)
    b = torch.tensor([[2.0, 0.0, 4.0], [-1e4, 1e4, 0.0]], requires_grad=True)
    js = study.js(a, b)
    torch.testing.assert_close(js, study.js(b, a))
    assert 0 < js < math.log(2)
    assert abs(study.js(a, a).item()) < 1e-6
    js.backward()
    for t in (a, b):
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_clean_duplicate_training_matches_baseline():
    rng = torch.Generator().manual_seed(5)
    x = torch.randn(36, 2, 2, 8, generator=rng)
    y = torch.randint(0, 5, (36, 2), generator=rng)
    aug = x.repeat(3, 1, 1, 1, 1)
    with torch.random.fork_rng():
        a = study.mv.fit(x, y, "joint", 10, epochs=2)
        b = study.fit(x, aug, y, "mixture", 10, epochs=2)
        torch.testing.assert_close(a(x), b(x), atol=0, rtol=0)
        with pytest.raises(ValueError):
            study.fit(x, aug[:2], y, "mixture", 10, epochs=2)
