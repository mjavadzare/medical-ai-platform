import pytest
import torch

from modules.diabetic_retinopathy.training import hierarchy as h


def test_allowed_mass_matches_enumeration_and_decode():
    eye = torch.randn(7, 2, 5, dtype=torch.double)
    patient = torch.randn(7, 5, dtype=torch.double)
    a, b = eye.softmax(-1).unbind(1)
    p = patient.softmax(-1)
    triples = torch.stack(
        [a[:, i] * b[:, j] * p[:, max(i, j)] for i in range(5) for j in range(5)], dim=1
    )
    torch.testing.assert_close(
        h.penalty(eye, patient, "mass"), -triples.sum(1).log().mean()
    )
    pair, maximum = h.decode(eye, patient)
    torch.testing.assert_close(pair[:, 0] * 5 + pair[:, 1], triples.argmax(1))
    assert torch.equal(maximum, pair.amax(1))
    torch.testing.assert_close(
        h.penalty(torch.zeros_like(eye), torch.zeros_like(patient), "mass"),
        torch.tensor(5.0, dtype=torch.double).log(),
    )


@pytest.mark.parametrize("kind", ["mass", "bounds", "cdf"])
def test_symmetry_gradients_and_conflict(kind):
    eye = torch.tensor([[[5.0, 0, 0, 0, 0], [4.0, 0, 0, 0, 0]]], requires_grad=True)
    patient = torch.tensor([[0.0, 0, 0, 0, 5.0]], requires_grad=True)
    loss = h.penalty(eye, patient, kind)
    torch.testing.assert_close(loss, h.penalty(eye.flip(1), patient, kind))
    assert loss > h.penalty(eye, eye[:, 0], kind)
    loss.backward()
    for tensor in (eye, patient):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert torch.isfinite(h.penalty(eye * 10000, patient * 10000, kind))
    with pytest.raises(ValueError):
        h.penalty(eye[:, :1], patient, kind)


def test_bounds_allow_correlated_eyes_and_cdf_matches_independence():
    eye = torch.zeros(3, 2, 5, dtype=torch.double)
    correlated = torch.zeros(3, 5, dtype=torch.double)
    independent = (
        torch.tensor([1.0, 3, 5, 7, 9], dtype=torch.double).log().expand(3, -1)
    )
    assert h.penalty(eye, correlated, "bounds") == 0
    assert h.penalty(eye, correlated, "cdf") > 0
    assert h.penalty(eye, independent, "cdf") < 1e-24
    assert h.penalty(eye, independent, "bounds") == 0
    with pytest.raises(ValueError):
        h.decode(eye, correlated * torch.nan)
