import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import explicit_model as model


def test_mask_grid_and_patient_features():
    x = torch.randn(6, 64, 25)
    x[:, :, 24] = 1
    bank = {"x": x, "y": torch.rand(6, 64, 4) > 0.75}
    net = model.fit_mask(bank, 10, 1)
    assert net(x).shape == (6, 64, 4)
    images = x.view(3, 2, 64, 25)
    emb = torch.rand(3, 2, 8)
    features = model.blocks(images, emb, net)
    assert [v.shape for v in features] == [(3, 24), (3, 8), (3, 10)]
    for a, b in zip(
        features, model.blocks(images.flip(1), emb.flip(1), net), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("arm", model.ARMS)
def test_no_target_fit(arm):
    rng = np.random.default_rng(2)
    x = [rng.normal(size=(20, k)) for k in (24, 16, 10)]
    y = np.array([0, 4] * 8)
    t = np.arange(16)
    a = model.classify(x, y, t, np.arange(16, 20), arm)
    for v in x:
        v[17:] = 1000
    b = model.classify(x, y, t, np.array([16]), arm)
    assert a[0] == pytest.approx(b[0])
    with pytest.raises(ValueError):
        model.classify(x, y, t, t, arm)


def test_nuisance_association():
    z = np.arange(10)
    assert model.association(z, z[:, None]) == pytest.approx(1)
    assert model.association(z, np.zeros((10, 1))) == 0
