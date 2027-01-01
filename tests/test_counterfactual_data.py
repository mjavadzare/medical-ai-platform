import numpy as np
import pytest

from modules.diabetic_retinopathy.training import counterfactual_data as cf


def test_guard_rejects_loss_and_inversion_and_checks_rare_class():
    base = np.array([10.0, -20.0, 1.0])
    labels = np.array([[True, True, False], [False, False, True]])
    assert cf.retention(base, base * 0.71, labels) == 1
    assert cf.retention(base, np.array([10, -20, -1]), labels) == 0
    assert cf.retention(base, base * 0.5, labels) == 0
    with pytest.raises(ValueError):
        cf.retention(base, base, np.zeros_like(labels))


def test_whole_image_backoff():
    rgb = np.full((48, 48, 3), 80, np.uint8)
    rgb[20:23, 20:23] = 200
    labels = [rgb[:, :, 1] > 100]
    changed = np.zeros_like(rgb)
    result, strength = cf.guard(rgb, changed, labels)
    assert strength == 0.25
    np.testing.assert_array_equal(result, rgb * 0.75)
    assert cf.retention(cf.contrast(rgb), cf.contrast(result), labels) >= 0.9


@pytest.mark.parametrize("name", [*cf.VIEWS, "compound"])
def test_views_deterministic_and_registered(name):
    x = np.random.default_rng(9).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    y = cf.transform(x, name)
    assert y.shape == x.shape and y.dtype == x.dtype and not np.array_equal(x, y)
    np.testing.assert_array_equal(y, cf.transform(x, name))
