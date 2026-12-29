import pytest
import torch

from modules.diabetic_retinopathy.training import encoder_specific as study


@pytest.mark.parametrize("schedule,family", [("frame", 1), ("filter", 2)])
def test_every_patient_gets_twenty_and_ten(schedule, family):
    indices = torch.tensor([3, 0, 4, 1, 2])
    aug = torch.arange(15).view(3, 5)
    out = torch.stack([study.select(aug, schedule, e, indices) for e in range(30)])
    assert torch.equal(out % 5, indices.expand_as(out))
    assert ((out // 5 == family).sum(0) == 20).all()
    assert ((out // 5 == 0).sum(0) == 10).all()


def test_matched_training_differs_only_with_changed_transforms():
    torch.manual_seed(42)
    x = torch.randn(8, 2, 2, 6)
    aug = x.expand(3, *x.shape).clone()
    y = torch.randint(0, 5, (8, 2))

    def train(s):
        return study.fit(x, aug, y, s, 42, epochs=3)(x)[1]

    a = train("frame")
    torch.testing.assert_close(a, train("filter"), atol=0, rtol=0)
    aug[2] += 1
    assert not torch.equal(a, train("filter"))
    torch.testing.assert_close(a, train("frame"), atol=0, rtol=0)
    aug[0] = torch.nan
    with pytest.raises(ValueError):
        train("frame")
