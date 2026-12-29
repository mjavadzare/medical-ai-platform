import hashlib

import pytest

from modules.diabetic_retinopathy.evaluation import deepdrid_download as data


def test_views_use_side_not_patient_max():
    raw = b"patient_id,image_id,left_eye_DR_Level,right_eye_DR_Level,patient_DR_Level\r\n7,7_r2,,4,4\r\n7,7_l1,0,,4\r\n7,7_l2,0,,4\r\n7,7_r1,,4,4\r\n"
    assert list(data.labels(raw).values()) == [(7, 0), (7, 0), (7, 4), (7, 4)]
    for before, after in [
        (b"7_l1", b"7_r2"),
        (b"7_l2,0", b"7_l2,1"),
        (b"7_l2", b"8_l2"),
        (b",4,4", b",5,4"),
    ]:
        with pytest.raises(ValueError):
            data.labels(raw.replace(before, after))
    with pytest.raises(ValueError):
        data.labels(raw.rsplit(b"7,7_r1", 1)[0])


def test_git_blob_verification():
    raw = b"\xff\xd8a"
    expected = hashlib.sha1(b"blob 3\0" + raw).hexdigest()
    data.check_image(raw, expected)
    with pytest.raises(ValueError):
        data.check_image(raw + b"x", expected)
