import pytest

from modules.diabetic_retinopathy.evaluation.tianjin_source import select


def test_complete_pairs_and_workbook_convention():
    rows = [
        (i, None, None, *grades)
        for i, grades in enumerate(
            [(1, 5, 5), (2, 3, 3), (6, 1, 6), (7, 4, 7), ("#N/A", 1, 1)]
        )
    ]
    files = [
        {"patient_id": str(i), "baseline_path": f"baseline/{i:05d}/{j}.jpg"}
        for i in range(5)
        for j in range(1 if i == 1 else 2)
    ]
    assert list(select(rows, files[::-1])) == [
        ((0, 4), ["baseline/00000/0.jpg", "baseline/00000/1.jpg"])
    ]
    for bad in [files + [files[0]], [dict(files[0], patient_id="2")]]:
        with pytest.raises(ValueError):
            list(select(rows, bad))
    with pytest.raises(ValueError):
        list(select(rows + rows, files))
    with pytest.raises(ValueError):
        list(select([(0, None, None, 1, 5, 1)], files[:2]))
