import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.ddr_sample import sample
from modules.diabetic_retinopathy.training.multisource_data import selected


def test_keep_only_clean_training_rows():
    keep = np.array([True, False, True, False])
    parts = np.array(["train", "train", "test", "test"])
    np.testing.assert_array_equal(selected(keep, parts), [True, False, False, False])


def test_ddr_sampling_is_order_independent():
    lines = [f"{i}.jpg {i % 6}".encode() for i in range(18)]
    result = sample(b"\n".join(lines), 2)
    assert [label for _, label in result] == [i // 2 for i in range(10)]
    assert result == sample(b"\n".join(lines[::-1]), 2)
    with pytest.raises(ValueError):
        sample(b"\n".join(lines), 4)
    with pytest.raises(ValueError):
        sample(b"\n".join(lines + lines), 1)
