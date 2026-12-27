import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_groupdro import (
    OLD,
    PRIOR,
    GroupEvaluation,
    assess,
    choose,
)
from modules.diabetic_retinopathy.training.train_grl import CONDITIONAL_DIR
from modules.diabetic_retinopathy.training.train_groupdro import (
    GROUPS,
    METHODS,
    OUTPUT,
    SEEDS,
)


def test_each_bootstrap_draw_reselects_weakest_group():
    groups = np.repeat(np.arange(10), 3)
    y = groups // 2
    pred = y.copy()
    pred[[0, 3]] = 4
    p = 0.05 + np.eye(5)[pred] * 0.75
    study = GroupEvaluation(groups, draws=50)
    point, samples = study.score(y, p)
    assert point["worst_recall"] == pytest.approx(2 / 3)
    assert point["mean_recall"] == pytest.approx(28 / 30)
    worst = []
    for i, ix in enumerate(study.indices):
        np.testing.assert_array_equal(np.bincount(groups[ix]), np.full(10, 3))
        recalls = [np.mean((pred[ix] == y[ix])[groups[ix] == g]) for g in range(10)]
        worst.append(np.argmin(recalls))
        assert samples["worst_recall"][i] == min(recalls)
    assert 0 in worst and 1 in worst
    with pytest.raises(ValueError, match="ten"):
        GroupEvaluation(groups[3:])


def test_replacement_requires_fixed_control_gain_and_stability():
    name = "dro_plain_05"
    base = {
        "gray_96": 0.04,
        "scale": 0.05,
        "auroc": 0.96,
        "macro_f1": 0.6,
        "worst_recall": 0.3,
    }
    methods = {k: {"mean": base.copy()} for k in (name, "dro_plain_fixed", PRIOR)}
    assert not assess(name, methods)["adaptive_gain"]
    methods[name]["mean"]["worst_recall"] = 0.4
    assert assess(name, methods)["replacement"]
    methods[name]["mean"]["gray_96"] = 0.041
    assert not assess(name, methods)["replacement"]
    methods[name]["mean"]["macro_f1"] = 0.58
    assert not assess(name, methods)["adaptive_gain"]


def test_published_worst_group_and_matched_controls():
    data = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    old = json.loads((CONDITIONAL_DIR / "comparison.json").read_text(encoding="utf-8"))
    assert data["split_sha256"] == old["split_sha256"]
    assert data["partition"] == "val/primary" and data["groups"] == list(GROUPS)
    counts = [
        n
        for cell in old["width_support"]
        for n in (sum(cell["val_counts"][:2]), cell["val_counts"][2])
    ]
    assert data["counts"] == counts and sum(counts) == data["n"] == old["n"]
    methods = data["methods"]
    assert set(methods) == set(OLD) | set(METHODS)
    for name, row in methods.items():
        mean = row["mean"]
        if name in OLD:
            for k in ("macro_f1", "qwk", "auroc", "primary", "gray_96", "scale", "ece"):
                assert mean[k] == old["methods"][name]["mean"][k]
        else:
            assert all(row[k] == v for k, v in assess(name, methods).items())
            assert set(row["references"]) == set(row["paired_delta_95"])
            for intervals in row["paired_delta_95"].values():
                assert all(
                    np.isfinite([a, b]).all() and a <= b for a, b in intervals.values()
                )
        for seed, run in zip(SEEDS, row["runs"], strict=True):
            assert run["seed"] == seed
            assert run["worst_recall"] == min(run["recall"])
            assert run["worst_ce"] == max(run["ce"])
            assert run["mean_recall"] == pytest.approx(np.mean(run["recall"]))
            correct = np.array(run["recall"]) * counts
            np.testing.assert_allclose(correct, np.round(correct))
        for key in ("worst_recall", "worst_ce", "mean_recall"):
            assert mean[key] == pytest.approx(np.mean([r[key] for r in row["runs"]]))
        for key in ("recall", "ce"):
            np.testing.assert_allclose(
                row["cell_" + key], np.mean([r[key] for r in row["runs"]], axis=0)
            )
    assert choose(methods) == data["selection"]
