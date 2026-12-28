import numpy as np

from modules.diabetic_retinopathy.evaluation.multisource_targets import screen


def test_exact_duplicates_and_phash_sensitivity():
    y = np.array([0, 1, 1, 2, 3, 4, 4, 2])
    keys = [
        ("a", 1),
        ("b", 2),
        ("b", 2),
        ("c", 3),
        ("c", 3),
        ("d", 255),
        ("e", 254),
        ("f", 65535),
    ]
    keep, sensitivity, info = screen(keys, y, [("a", 1)])
    np.testing.assert_array_equal(np.flatnonzero(keep), [1, 5, 6, 7])
    np.testing.assert_array_equal(sensitivity, [False, False, False, True])
    assert info == {
        "exact_source_rows": 1,
        "exact_target_groups": 2,
        "phash_within": 1,
        "phash_cross": 1,
        "flagged": 3,
    }
