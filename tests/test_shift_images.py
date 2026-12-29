import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import shift_images as images


def test_frame_stats_ignore_background_and_keep_blank_fields():
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    np.testing.assert_array_equal(images.describe(rgb), np.zeros(66))
    rgb[56:168, 56:168] = 100
    x = images.describe(rgb)
    assert x[:64].mean() == pytest.approx(0.25)
    assert x[64] == 100 and x[65] == 0
    rgb[56:112, 56:168] = 200
    y = images.describe(rgb)
    np.testing.assert_array_equal(x[:64], y[:64])
    assert y[64] == 150 and y[65] == 50
    with pytest.raises(ValueError):
        images.describe(rgb[:, :, 0])
