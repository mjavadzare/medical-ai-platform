import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import lesion_regions as lr


@pytest.mark.parametrize("size", lr.SIZES)
def test_contrast_channels_and_field(size):
    rgb = np.full((size, size, 3), 100, np.uint8)
    flat = lr.regions(rgb)
    assert flat.shape == (64, lr.CHANNELS)
    assert np.allclose(flat[:, 6:-1], 0)
    assert (flat[:, -1] == 1).all()
    rgb[18:22, 18:22] = 10
    rgb[45:49, 45:49] = 220
    # Keep the red field channel fixed.
    rgb[:, :, 0] = 100
    x = lr.regions(rgb)
    assert x[:, 6].max() > 0 and x[:, 9].max() > 0
    black = lr.regions(np.zeros_like(rgb))
    assert np.isfinite(black).all() and not black.any()


def test_region_bank_orders_fields_and_fails_closed():
    entry = {
        "x": torch.zeros(2, 2, 2, 2, 64, lr.CHANNELS),
        "grades": torch.zeros(2, 2, dtype=torch.long),
        "strict": torch.ones(2, dtype=torch.bool),
    }
    assert len(lr.validate(entry, "train")) == 3
    with pytest.raises(ValueError):
        lr.validate(entry, "odir")
    entry["x"][0] = torch.nan
    with pytest.raises(ValueError):
        lr.validate(entry, "train")
