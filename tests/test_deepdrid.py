import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import deepdrid as data


def test_exclusion_is_patient_wide_and_perceptual_is_secondary():
    ids = np.repeat([1, 2, 3, 4, 5], 2)
    keys = [(str(i), 255 << (i * 8)) for i in range(10)]
    keys[6] = keys[5]
    bank = {"old": [keys[0], ("near", keys[2][1] ^ 15)]}
    main, strict, info = data.screen(keys, ids, bank)
    assert ids[main].tolist() == [2, 2, 5, 5]
    assert ids[strict].tolist() == [5, 5]
    assert info["old"] == {"images": 2, "exact_pairs": 1, "perceptual_pairs": 1}
    assert info["within"]["exact_pairs"] == 1
    with pytest.raises(ValueError):
        data.screen(keys, ids[:-1], bank)


def test_within_candidate_marks_both_patients():
    ids = np.array([1, 2, 3])
    main, strict, _ = data.screen([("a", 0), ("b", 15), ("c", 65535)], ids, {})
    assert main.all() and strict.tolist() == [False, False, True]
    stats = data.describe(np.array([4, 3, 1]), ids, strict)
    assert stats["severe_patients"] == 0 and stats["grades"] == [0, 1, 0, 0, 0]
