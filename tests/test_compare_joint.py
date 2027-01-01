from collections import defaultdict

import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_joint as study
from modules.diabetic_retinopathy.evaluation.compare_joint import summarize


def test_signed_interaction_and_paired_drift():
    pairs = np.array([[0.25, -0.25], [0.5, -0.5]])
    shifts = {
        "local": {"fusion": pairs, "consistent": pairs, "joint": pairs},
        "global": {"fusion": pairs, "consistent": -pairs, "joint": -pairs},
        "both": {"fusion": pairs * 2, "consistent": pairs * 0, "joint": pairs * 0.5},
    }
    stats = summarize(shifts)
    assert stats["mean_absolute_interaction"] == {
        "fusion": 0,
        "consistent": 0,
        "joint": 0.1875,
    }
    row = stats["both"]["joint"]
    assert row["sample"] == 2 and row["mae"] == 0.1875
    assert row["delta"] == pytest.approx(-0.5625)
    assert row["ci95"] == pytest.approx([-0.5625] * 2)
    assert row["vs_consistent_ci95"] == pytest.approx([0.1875] * 2)


def test_change_one_branch_at_a_time(monkeypatch):
    def scores(net, x, e):
        return (x.flatten(1).mean(1) + e.flatten(1).mean(1)).numpy()

    def predict(net, x, e):
        return {"probability": scores(net, x, e), "share": np.full(len(x), 0.5)}

    def baseline(seed, bank, raw):
        return dict.fromkeys(("fusion", "consistent"), np.array([0.0, 0.5, 1.0]))

    monkeypatch.setattr(study.cf, "transfer", lambda *args: baseline)
    monkeypatch.setattr(study.cf, "scores", scores)
    monkeypatch.setattr(study.model, "predict", predict)
    ix = torch.tensor([2, 0])
    clean = torch.tensor([0.0, 0.25, 0.5])[:, None, None].expand(-1, 2, 1)
    bank = {"x": clean[:, :, None, None, :, None].expand(-1, -1, 1, 2, -1, -1)}
    sample = {"index": ix, "local": clean[ix] + 0.125, "global": clean[ix] - 0.25}
    changes, shares = [defaultdict(lambda: defaultdict(list)) for _ in range(2)]
    nets = {(k, 10): None for k in study.model.ARMS}
    run = study.transfer(
        {10: None}, {("consistent", 10): None}, nets, sample, changes, shares
    )
    result = run(10, bank, {"dinov3": clean})
    for arm in result:
        for k, d in zip(
            ("local", "global", "both"), (0.125, -0.25, -0.125), strict=True
        ):
            np.testing.assert_allclose(changes[k][arm], d)
