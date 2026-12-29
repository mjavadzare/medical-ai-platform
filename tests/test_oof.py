import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import oof


def test_components_are_transitive_and_source_specific():
    groups, audit = oof.source_groups(
        ["A", "A", "B"], [("a", 0), ("b", 15), ("c", 255)]
    )
    assert groups[0] == groups[1] != groups[2]
    assert len(set(groups[3:])) == 1
    assert not set(groups[:3]) & set(groups[3:])
    assert audit["idrid_edges"] == 2
    with pytest.raises(ValueError):
        oof.source_groups(["A"], [("a", 0), ("a", 1)])


def test_reproducible_group_split_and_missing_cell():
    y = torch.arange(200) % 5
    d = torch.arange(200) % 2
    groups = np.arange(200) // 2
    ids = oof.folds(y, d, groups)
    assert torch.equal(ids, oof.folds(y, d, groups))
    assert torch.equal(ids[::2], ids[1::2])
    assert set(ids.tolist()) == set(range(5))
    with pytest.raises(ValueError):
        oof.folds(y, d * 0, groups)


def test_teacher_never_trains_on_predicted_rows(monkeypatch):
    x = torch.arange(100).float()[:, None]
    y = torch.arange(100) % 5
    d = torch.arange(100) % 2
    ids = torch.arange(100) // 20
    calls = []

    def fit(train, labels, domains, arm, seed):
        rows = train[:, 0].long()
        assert torch.equal(labels, y[rows]) and torch.equal(domains, d[rows])
        assert arm == "dro" and len(rows) == 80
        calls.append(seed)

        def model(test):
            assert not set(rows.tolist()) & set(test[:, 0].tolist())
            return test.expand(-1, 5) + seed

        return model

    monkeypatch.setattr(oof.multi, "fit", fit)
    logits = oof.predict(x, y, d, ids)
    assert calls == list(oof.multi.SEEDS) * 5
    for i, seed in enumerate(oof.multi.SEEDS):
        torch.testing.assert_close(logits[i], x.expand(-1, 5) + seed)
    with pytest.raises(ValueError):
        oof.predict(x, y, d, ids - 1)
