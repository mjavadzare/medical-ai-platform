import pytest

from modules.diabetic_retinopathy.evaluation import deepdrid_download as src
from modules.diabetic_retinopathy.training.multiview_download import groups

CSV = b"patient_id,image_id,left_eye_DR_Level,right_eye_DR_Level,patient_DR_Level\n1,1_r2,,4,4\n1,1_l2,2,,4\n1,1_l1,2,,4\n1,1_r1,,4,4\n"


def test_order_and_nonstandard_views():
    assert groups(CSV) == ({1: (("1_l1", "1_l2", "1_r1", "1_r2"), (2, 4))}, 0)
    assert groups(CSV.replace(b"1_r1", b"1_r3")) == ({}, 1)
    assert groups(CSV.replace(b"1_r1,,4", b"1_r3,4,")) == ({}, 1)


def test_download_retries_partial_read(monkeypatch):
    from io import BytesIO

    attempts = []

    def open_retry(url, timeout):
        attempts.append(url)
        if len(attempts) == 1:
            raise src.IncompleteRead(b"a", 1)
        return BytesIO(b"ab")

    monkeypatch.setattr(src, "urlopen", open_retry)
    monkeypatch.setattr(src, "sleep", lambda t: None)
    assert src.fetch("example") == b"ab" and len(attempts) == 2


@pytest.mark.parametrize(
    "new", [b"1_l1,3,,4", b"1_l1,2,,3", b"1_l2,2,,4", b"2_l1,2,,4"]
)
def test_wrong_patient_eye_or_view(new):
    with pytest.raises(ValueError):
        groups(CSV.replace(b"1_l1,2,,4", new))
