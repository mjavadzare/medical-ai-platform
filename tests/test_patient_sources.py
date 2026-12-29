import hashlib

import pytest

from modules.diabetic_retinopathy.evaluation import patient_sources as src


def test_order_ignores_grades_and_source_order():
    def records(offset):
        return [
            f"{i}_{s},{(i + j + offset) % 5}"
            for i in range(1, 15)
            for j, s in enumerate(src.SIDES)
        ]

    a = src.pairs(("image,level\n" + "\n".join(records(0))).encode())
    b = src.pairs(("image,level\n" + "\n".join(reversed(records(1)))).encode())
    assert [p for p, _ in a] == [p for p, _ in b]
    for p, grades in a:
        assert grades == (int(p) % 5, (int(p) + 1) % 5)


@pytest.mark.parametrize(
    "body", ["1_left,0", "1_left,0\n1_left,4", "1_left,2\n1_right,5", "x,0"]
)
def test_invalid_pairs(body):
    with pytest.raises(ValueError):
        src.pairs(("image,level\n" + body).encode())


def test_range_reader_crosses_blocks_and_refuses_cropped_bytes(monkeypatch, tmp_path):
    for key, value in {
        "EYE": tmp_path,
        "STEP": 4,
        "END": 6,
        "TAIL": 9,
        "SIZE": 12,
        "TAIL_SHA": hashlib.sha256(b"xyz").hexdigest(),
    }.items():
        monkeypatch.setattr(src, key, value)
    for name, data in [("tail", b"xyz"), ("0", b"abcd"), ("4", b"ef")]:
        (tmp_path / name).write_bytes(data)
    archive = src.Archive()
    archive.seek(2)
    assert archive.read(4) == b"cdef"
    with pytest.raises(ValueError):
        archive.read(1)
    archive.seek(-3, 2)
    assert archive.read() == b"xyz"
    (tmp_path / "tail").write_bytes(b"bad")
    with pytest.raises(ValueError):
        src.Archive()
