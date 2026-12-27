import json

import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_foundation as cf
from modules.diabetic_retinopathy.evaluation.severity import fold_ids
from modules.diabetic_retinopathy.training.mitigation import clean_metrics, predict


def test_qualification_requires_improvement_and_preservation():
    ref = {
        "macro_f1": 0.60,
        "ap3": 0.7,
        "mae": 0.29,
        "auroc": 0.97,
        "worst_recall": np.float64(0.25),
        "primary": 0.045,
        "drift3": 0.037,
    }
    ok = {**ref, "macro_f1": 0.61}
    assert json.dumps(cf.qualifies(ok, ref)) == "true"
    for key, bad in {
        "macro_f1": 0.60,
        "ap3": 0.69,
        "mae": 0.30,
        "auroc": 0.95,
        "worst_recall": 0.24,
        "primary": 0.046,
        "drift3": 0.038,
    }.items():
        assert not cf.qualifies({**ok, key: bad}, ref)


def test_readout_evaluation_checks_replay_and_draws(monkeypatch):
    torch.set_num_threads(1)
    y = np.tile(np.arange(5), 10)
    x = torch.eye(5)[y] * 4
    width = torch.tensor([160, 180, 200, 160, 210] * 10)
    original = {"width": width, "eligible": torch.ones(len(y), dtype=torch.bool)}
    group = cf.GroupEvaluation(np.arange(len(y)) % 10, draws=7)
    folds = fold_ids(y)
    probe = torch.nn.Identity()
    monkeypatch.setattr(cf, "restore", lambda *args: (probe, None))
    p = predict(probe, x)
    views = {
        "train": {"original": x},
        "val": {k: x for k in ("original", "gray_32", "gray_96", "scale", "outline")},
    }
    report = {
        "spec": cf.spec("dinov2_cls", "consistent", {}),
        "runs": [
            {"seed": s, "validation": clean_metrics(y, p, width)} for s in cf.SEEDS
        ],
    }
    args = ("dinov2_cls", "consistent", report, {}, views, original, y, group, folds)
    row, samples = cf.summarize(*args)
    assert row["mean"]["macro_f1"] == 1
    assert row["mean"]["drift3"] == 0
    np.testing.assert_allclose(samples["ap3"], np.ones(7))
    report["runs"][0]["validation"]["macro_f1"] = 0
    with pytest.raises(ValueError, match="validation predictions"):
        cf.summarize(*args)
    report["runs"].reverse()
    with pytest.raises(ValueError, match="training report"):
        cf.summarize(*args)
