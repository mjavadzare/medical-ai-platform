from io import BytesIO

import numpy as np
from PIL import Image

from modules.diabetic_retinopathy.training import joint_views as data


def test_balanced_assignment_and_order():
    z = data.assignment(200)
    assert np.bincount(z).tolist() == [50] * 4
    np.testing.assert_array_equal(z, data.assignment(200))


def test_same_change_on_both_resolutions():
    rgb = np.random.default_rng(13).integers(0, 255, (600, 700, 3), dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, "PNG")
    raw = stream.getvalue()
    x, y, local, changed = data.views((raw, "compound"))
    assert x.shape == y.shape == (224, 224, 3)
    np.testing.assert_array_equal(data.cf.transform(x, "compound"), y)
    large = data.cf.original(raw)
    np.testing.assert_array_equal(local, data.regions.regions(large))
    np.testing.assert_array_equal(
        changed, data.regions.regions(data.cf.transform(large, "compound"))
    )
