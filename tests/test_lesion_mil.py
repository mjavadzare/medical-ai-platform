import pytest
import torch

from modules.diabetic_retinopathy.training import lesion_mil as mil


def sample():
    x = torch.randn(10, 2, 2, 8, 25)
    x[..., -1] = 1
    x[..., 0, -1] = 0
    return x


@pytest.mark.parametrize("arm", mil.ARMS)
def test_mask_and_permutation(arm):
    x = sample()
    x[0] = 0
    model = mil.Specialist(arm)
    model.normalize(x)
    pred, w = model(x)
    assert torch.isfinite(pred).all() and (pred[0] == -30).all()
    assert not w[..., 0].any()
    torch.testing.assert_close(w[1:].sum(-1), torch.ones_like(pred[1:]))
    torch.testing.assert_close(pred, model(x.flip(-2))[0])
    torch.testing.assert_close(mil.predict(model, x), mil.predict(model, x.flip(2)))


def test_weight_only_shared_severe_errors():
    y = torch.tensor([[3, 0], [1, 0], [0, 4]])
    p = torch.eye(5)[[[0, 1], [1, 0], [2, 4]], :]
    d = torch.eye(5)[[[2, 3], [1, 0], [2, 2]], :]
    assert mil.shared_misses(y, p, d).tolist() == [
        [True, False],
        [False, False],
        [True, False],
    ]
    with pytest.raises(ValueError):
        mil.fit(
            sample(),
            torch.zeros(10, 2),
            torch.ones(10, 2, dtype=torch.bool),
            "complementary",
            10,
            1,
        )


def test_patient_crossfit_and_refit():
    y = torch.tensor([[0, 2], [4, 3]] * 5)
    x = sample()
    flags = (y[:, 0:1] >= 3).expand(-1, 2)
    scores, model = mil.crossfit(x, y, flags, "complementary", 10, 1)
    assert scores.shape == (10, 2) and scores.isfinite().all()
    torch.testing.assert_close(model.mu, x[..., 1:, :-1].mean((0, 1, 2, 3)))
