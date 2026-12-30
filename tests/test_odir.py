import pytest

from modules.diabetic_retinopathy.evaluation import odir


def sample(left="normal fundus", right="severe nonproliferative retinopathy", flag=1):
    meta, photos = [], []
    for name in ("7_right.jpg", "7_left.jpg"):
        meta.append(
            {
                "ID": "7",
                "filename": name,
                "Patient Age": "40",
                "Patient Sex": "Male",
                "D": flag,
                "Left-Fundus": "7_left.jpg",
                "Right-Fundus": "7_right.jpg",
                "Left-Diagnostic Keywords": left,
                "Right-Diagnostic Keywords": right,
            }
        )
        photos.append(
            {
                "patient_id": 7,
                "age": 40,
                "sex": "male",
                "image": {"path": name, "bytes": name.encode()},
            }
        )
    return meta, photos


def test_pair_in_eye_order_and_require_complete_record():
    meta, photos = sample()
    rows, inventory = odir.select(meta, photos)
    assert rows == [((0, 3), [b"7_left.jpg", b"7_right.jpg"])]
    assert inventory == {"ids": 1, "complete": 1, "eligible": 1}
    assert not odir.select(meta[:1], photos[:1])[0]
    with pytest.raises(ValueError):
        odir.select(meta, photos[:1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"left": "cataract"},
        {"right": "laser spot，severe nonproliferative retinopathy"},
        {"flag": 0},
        {"right": "normal fundus"},
        {"left": "diabetes"},
    ],
)
def test_no_implicit_labels(kwargs):
    assert not odir.select(*sample(**kwargs))[0]


def test_alignment_and_conflicts():
    meta, photos = sample()
    with pytest.raises(ValueError, match="mismatch"):
        odir.select(meta, photos[::-1])
    with pytest.raises(ValueError, match="Inconsistent"):
        odir.select(meta * 2, photos * 2)
    meta[0]["D"] = 0
    with pytest.raises(ValueError, match="Inconsistent"):
        odir.select(meta, photos)
    photos[0]["patient_id"] = 8
    with pytest.raises(ValueError, match="mismatch"):
        odir.select(meta, photos)


def test_check_release_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(odir, "ROOT", tmp_path)
    (tmp_path / "train.parquet").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="release"):
        odir.check_files(False)
