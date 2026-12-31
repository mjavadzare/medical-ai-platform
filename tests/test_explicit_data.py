import numpy as np
import pytest

from modules.diabetic_retinopathy.training import explicit_data as study


def test_tiny_lesions_keep_spatial_alignment():
    y = np.zeros((32, 64), np.uint8)
    y[3, 7] = 255
    y[4, 8] = 255
    y[-1, -1] = 255
    assert np.flatnonzero(study.occupancy(y)).tolist() == [0, 9, 63]
    with pytest.raises(ValueError):
        study.occupancy(y[1:])


def test_file_inventory():
    files = [item for k in study.masks.FILES for item in study.masks.files(k)]
    assert len(files) == 6 and len({sha for _, sha in files}) == 6
    assert all(len(sha) == 64 for _, sha in files)
