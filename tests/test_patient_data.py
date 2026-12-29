import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import patient_data as data


def test_exclude_complete_patients_and_separate_internal_candidates():
    keys = [(str(i), 255 << 8 * i) for i in range(12)]
    keys[5] = keys[6]
    keys[9] = ("near", keys[10][1] ^ 1)
    refs = {"previous": [("0", 0), ("cross", keys[3][1] ^ 15)]}
    keep, strict, counts = data.screen(keys, 2, refs)
    np.testing.assert_array_equal(keep, [False, False, False, False, True, True])
    assert not strict.any()
    assert counts["previous"] == {"images": 2, "exact_pairs": 1, "perceptual_pairs": 1}
    assert counts["within"] == {"images": 12, "exact_pairs": 1, "perceptual_pairs": 1}
    with pytest.raises(ValueError):
        data.screen(keys[:-1], 4, refs)


def test_four_fields_share_exclusions():
    keys = [(str(i), 255 << 8 * i) for i in range(8)]
    keep, strict, _ = data.screen(keys, 4, {"previous": [keys[3]]})
    np.testing.assert_array_equal(keep, [False, True])
    np.testing.assert_array_equal(keep, strict)
