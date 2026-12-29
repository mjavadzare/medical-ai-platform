import numpy as np
from PIL import Image

from modules.diabetic_retinopathy.training import robust_data as data


def test_deterministic_patient_parameters_and_complete_frame():
    params = [data.parameters(i) for i in range(200)]
    assert params == [data.parameters(i) for i in range(200)]
    assert {p[-1] for p in params} == set(data.SETTINGS["filters"])
    assert {p[-2] for p in params} == set(data.SETTINGS["sizes"])
    for w, h, x, y, _, _ in params:
        assert 160 <= w <= 216 and 160 <= h <= 216 and abs(w - h) <= 24
        assert x >= 0 and y >= 0 and x + w <= 224 and y + h <= 224
    image = Image.new("RGB", (490, 520), "white")
    _, transformed = data.variants(image, 12)
    w, h, x, y, _, _ = params[12]
    canvas = transformed["geometry"]
    assert canvas[y : y + h, x : x + w].min() == 255
    assert np.count_nonzero(canvas) == 3 * w * h


def test_only_geometry_pads_and_clean_matches_historical_resize():
    raw = np.random.default_rng(1).integers(0, 256, (512, 488, 3), dtype=np.uint8)
    native = Image.fromarray(raw)
    clean, aug = data.variants(native, 1)
    np.testing.assert_array_equal(clean, data.ood_data.resize(native))
    assert tuple(aug) == data.FAMILIES
    for key, x in aug.items():
        assert x.shape == clean.shape and x.dtype == np.uint8
        assert not np.array_equal(x, clean)
        if key != "geometry":
            assert x[0, 0].sum() > 0
