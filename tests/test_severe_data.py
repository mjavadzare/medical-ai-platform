import pytest

from modules.diabetic_retinopathy.evaluation import severe_data as data


def test_membership_excludes_whole_development_draw():
    rows = [(str(i), (i % 5, 0)) for i in range(17563)]
    rows[4000] = ("4000", (0, 4))
    workload, severe = data.partition(rows)
    assert workload == rows[2500:4000]
    assert severe[0] == rows[4000]
    assert severe == [entry for entry in rows[4000:] if max(entry[1]) >= 3]
    seen = {k for k, _ in rows[:4000]}
    assert seen.isdisjoint(k for k, _ in severe)
    with pytest.raises(ValueError):
        data.partition(rows[:-1])
    rows[-1] = rows[0]
    with pytest.raises(ValueError):
        data.partition(rows)
