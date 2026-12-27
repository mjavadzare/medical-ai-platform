"""Verify the published results against all 60 per-seed runs without model weights."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_grl import PRIOR, screen
from modules.diabetic_retinopathy.evaluation.compare_mitigation import means
from modules.diabetic_retinopathy.training.frame_features import identity, partitions
from modules.diabetic_retinopathy.training.mitigation import ARMS, REPORT, SEEDS
from modules.diabetic_retinopathy.training.train_grl import (
    EXPERIMENTS,
    OUTPUT,
    SETTINGS,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_grl_comparison_and_selection():
    frames, digest = partitions()
    out = read(OUTPUT / "comparison.json")
    old = read(REPORT / "comparison.json")
    assert out["split_sha256"] == digest == old["split_sha256"]
    assert out["prior"] == old["selection"] == PRIOR
    assert out["partition"] == "val/primary" and out["n"] == len(frames["val"])
    assert out["eligible"] == old["eligible"]
    methods = out["methods"]
    assert set(methods) == set(ARMS) | set(EXPERIMENTS)
    passing = []
    for name, row in methods.items():
        new = name in EXPERIMENTS
        training = read((OUTPUT if new else REPORT) / f"{name}.json")
        if new:
            assert training["config"] == SETTINGS
            assert training["train_key"] == identity(
                frames["train"], "train", "original", digest
            )
            assert (training["recipe"], training["max_strength"]) == EXPERIMENTS[name]
        else:
            prior = old["methods"][name]["mean"]
            assert {k: row["mean"][k] for k in prior} == prior
        for seed, run, stress in zip(SEEDS, training["runs"], row["runs"], strict=True):
            assert seed == run["seed"] == stress["seed"]
            if new:
                assert np.asarray(run["loss_task_domain"]).shape == (30, 2)
                cm = run["validation"]["confusion"]
                np.testing.assert_array_equal(
                    np.sum(cm, axis=1), np.bincount(frames["val"].diagnosis)
                )
            assert stress["gray_96"]["n"] == out["eligible"]
            assert stress["scale"]["n"] == out["n"]
        clean = {
            k: np.mean([run["validation"][k] for run in training["runs"]])
            for k in training["mean_validation"]
        }
        expected = means(clean, row["runs"])
        for key in (
            ["hidden_probe", "adversary", "output_probe"] if new else ["output_probe"]
        ):
            expected[key] = np.mean([run[key] for run in row["runs"]])
        assert row["mean"] == pytest.approx(expected)
        if new and training["max_strength"] > 0:
            assert row["control"] == name.split("_")[0] + "_control"
            flags = screen(
                row["mean"], methods[row["control"]]["mean"], methods[PRIOR]["mean"]
            )
            assert all(row[k] == v for k, v in flags.items())
            if flags["replacement"]:
                passing.append(name)
    assert out["selection"] == min(
        passing, key=lambda name: methods[name]["mean"]["primary"], default=PRIOR
    )
