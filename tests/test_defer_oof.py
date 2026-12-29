import pytest
import torch

from modules.diabetic_retinopathy.training import defer_oof as study


def test_patient_fold_balance():
    y = torch.stack([torch.arange(50) % 5, torch.zeros(50, dtype=torch.long)], 1)
    ids = study.folds(y)
    assert torch.equal(ids, study.folds(y.flip(1)))
    for i in range(5):
        assert torch.bincount(y[ids == i].amax(1)).tolist() == [2] * 5


def test_crossfit_isolates_all_views_and_normalization(monkeypatch):
    x = torch.arange(80.0).reshape(10, 2, 2, 2)
    y = torch.arange(20).reshape(10, 2) % 5
    ids = torch.arange(10) % 5
    calls = []

    def fit(train, labels, arm, seed):
        i = len(calls)
        calls.append(i)
        other = ids != i
        mu, scale = study.mv.normalize(x[other])
        torch.testing.assert_close(train, (x[other] - mu) / scale)
        assert torch.equal(labels, y[other])
        assert (arm, seed) == ("joint", 10)

        def predict(held):
            torch.testing.assert_close(held, (x[~other] - mu) / scale)
            logits = torch.eye(5)[i].expand(len(held), 5)
            return logits[:, None].expand(-1, 2, -1), logits

        return predict

    monkeypatch.setattr(study.mv, "fit", fit)
    result = study.crossfit(x, y, ids, 10)
    assert len(calls) == 5
    assert torch.equal(result.argmax(2), ids[:, None].expand(-1, 3))
    with pytest.raises(ValueError):
        study.crossfit(x, y, ids - 1, 10)
