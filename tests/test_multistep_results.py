"""Check aggregate results using only the manifest and versioned reports."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_mitigation import means
from modules.diabetic_retinopathy.evaluation.compare_multistep import assess, choose
from modules.diabetic_retinopathy.training.frame_features import identity, partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import (
    ALTERNATING,
    MULTISTEP,
    OUTPUT,
    setting,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_full_multistep_report():
    frames, digest = partitions()
    previous = read(OUTPUT / "comparison.json")
    study = read(MULTISTEP / "comparison.json")
    assert study["split_sha256"] == digest == previous["split_sha256"]
    assert study["partition"] == "val/primary" and study["n"] == len(frames["val"])
    assert study["eligible"] == previous["eligible"]
    assert study["seeds"] == list(SEEDS)
    methods = study["methods"]
    assert set(methods) == set(previous["methods"]) | set(ALTERNATING)
    for name, row in previous["methods"].items():
        result = methods[name]["mean"]
        assert {k: result[k] for k in row["mean"]} == row["mean"]
        if "adversary" in result:
            assert result["probe_gap"] == pytest.approx(
                np.mean([abs(r["adversary"] - r["hidden_probe"]) for r in row["runs"]])
            )
    for name in ALTERNATING:
        row = methods[name]
        training = read(MULTISTEP / f"{name}.json")
        assert training["arm"] == name
        assert (
            training["recipe"],
            training["max_strength"],
            training["config"],
        ) == setting(name)
        assert training["train_key"] == identity(
            frames["train"], "train", "original", digest
        )
        for seed, run, stress in zip(SEEDS, training["runs"], row["runs"], strict=True):
            assert seed == run["seed"] == stress["seed"]
            assert np.shape(run["loss_task_domain"]) == (30, 2)
            np.testing.assert_array_equal(
                np.sum(run["validation"]["confusion"], axis=1),
                np.bincount(frames["val"].diagnosis),
            )
            assert stress["gray_96"]["n"] == study["eligible"]
            assert stress["scale"]["n"] == study["n"]
            assert stress["probe_gap"] == pytest.approx(
                abs(stress["hidden_probe"] - stress["adversary"])
            )
        clean = {
            k: np.mean([r["validation"][k] for r in training["runs"]])
            for k in training["mean_validation"]
        }
        assert clean == pytest.approx(training["mean_validation"])
        expected = means(clean, row["runs"])
        for k in ("hidden_probe", "adversary", "output_probe", "probe_gap"):
            expected[k] = np.mean([r[k] for r in row["runs"]])
        assert row["mean"] == pytest.approx(expected)
        assert all(row[k] == v for k, v in assess(name, methods).items())
        assert set(row["paired_delta_95"]) == set(row["references"])
        for intervals in row["paired_delta_95"].values():
            assert all(
                np.isfinite([lo, hi]).all() and lo <= hi
                for lo, hi in intervals.values()
            )
    assert choose(methods) == study["selection"]
