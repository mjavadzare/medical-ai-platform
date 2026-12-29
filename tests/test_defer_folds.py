import pytest
import torch

from modules.diabetic_retinopathy.training import defer_folds as folds


def test_fold_specific_teacher_targets_and_normalization(monkeypatch):
    ids = torch.arange(50) // 10
    big = torch.arange(50).float()[:, None]
    small = big.square()
    y = torch.arange(50) % 5
    domain = y % 2
    held = torch.stack([big.expand(-1, 5) + s for s in folds.distill.SEEDS])
    calls = []

    class Head(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.seed = seed

        def forward(self, x):
            return x.expand(-1, 5) + self.seed

    def teacher(x, labels, d, arm, seed):
        ix = x[:, 0].long()
        assert len(ix) == 40 and len(ids[ix].unique()) == 4
        assert torch.equal(y[ix], labels) and torch.equal(domain[ix], d)
        return Head(seed)

    def student(arm, seed, z, labels, x, targets):
        assert arm == "soft"
        ix = x[:, 0].long()
        assert torch.equal(targets, held[:, ix])
        mu = small[ix].mean(0)
        scale = small[ix].std(0, correction=0)
        torch.testing.assert_close(z, (small[ix] - mu) / scale)
        calls.append(seed)
        expected = ~torch.isin(torch.arange(50), ix)

        def run(test):
            torch.testing.assert_close(test, (small[expected] - mu) / scale)
            return (torch.full((len(test), 5), float(seed)),)

        return run

    monkeypatch.setattr(folds.multi, "fit", teacher)
    monkeypatch.setattr(folds.distill, "fit", student)
    result = folds.cross_fit(ids, domain, y, big, small, held)
    assert calls == list(folds.distill.SEEDS) * 5
    assert torch.equal(result, held - big)
    with pytest.raises(AssertionError):
        folds.cross_fit(ids, domain, y, big, small, held + 1)
    with pytest.raises(ValueError):
        folds.cross_fit(ids * 0, domain, y, big, small, held)
