import pytest
import torch

from modules.diabetic_retinopathy.training.train_multisource import ARMS, fit, partners


def test_partner_constraints():
    g = torch.cat([torch.arange(10), torch.arange(0, 10, 2)])
    i = partners(g, torch.Generator().manual_seed(10))
    assert torch.equal(g[i] // 2, g // 2)
    assert torch.all(g[i] % 2 != g % 2)
    with pytest.raises(ValueError):
        partners(g[:9], torch.Generator())


@pytest.mark.parametrize("arm", ARMS)
def test_source_only_training(arm):
    g = torch.arange(10)
    x = torch.eye(10)

    def run():
        return fit(x, g // 2, g % 2, arm, 10, epochs=2)(x)

    before = run()
    torch.testing.assert_close(before, run())
    x[1::2] *= 2
    assert not torch.equal(before, run())
    with pytest.raises(ValueError):
        fit(x, g // 2, g * 0, arm, 10, epochs=2)
