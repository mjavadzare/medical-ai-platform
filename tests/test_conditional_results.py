"""Check the published comparison from tracked data alone."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_conditional import assess, choose
from modules.diabetic_retinopathy.evaluation.compare_mitigation import means
from modules.diabetic_retinopathy.training.frame_features import identity, partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import (
    CONDITIONAL,
    CONDITIONAL_DIR,
    MULTISTEP,
    setting,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_conditional_metrics_and_selection():
    frames, digest = partitions()
    data = read(CONDITIONAL_DIR / "comparison.json")
    prior = read(MULTISTEP / "comparison.json")
    assert data["split_sha256"] == digest == prior["split_sha256"]
    assert data["partition"] == "val/primary" and data["n"] == len(frames["val"])
    assert data["eligible"] == prior["eligible"] and data["prior"] == prior["selection"]
    assert data["seeds"] == list(SEEDS)
    methods = data["methods"]
    assert set(methods) == set(prior["methods"]) | set(CONDITIONAL)
    for grade, cell in enumerate(data["width_support"]):
        assert cell["grade"] == grade
        for split in ("train", "val"):
            assert (
                sum(cell[split + "_counts"]) == frames[split].diagnosis.eq(grade).sum()
            )
        assert (
            cell["bins"]
            == np.argsort(-np.array(cell["train_counts"]), kind="stable")[:2].tolist()
        )
        assert cell["n_val_probe"] == sum(cell["val_counts"][k] for k in cell["bins"])
    for name, row in methods.items():
        for k, values in row["by_grade"].items():
            assert len(values) == 5 and all(0 <= v <= 1 for v in values)
            assert np.mean(values) == pytest.approx(row["mean"][k])
        if name not in CONDITIONAL:
            previous = prior["methods"][name]["mean"]
            assert previous == {k: row["mean"][k] for k in previous}
            continue
        train = read(CONDITIONAL_DIR / f"{name}.json")
        assert (train["recipe"], train["max_strength"], train["config"]) == setting(
            name
        )
        assert train["train_key"] == identity(
            frames["train"], "train", "original", digest
        )
        for seed, run, stress in zip(SEEDS, train["runs"], row["runs"], strict=True):
            assert run["seed"] == stress["seed"] == seed
            assert np.shape(run["loss_task_domain"]) == (30, 2)
            assert stress["gray_96"]["n"] == data["eligible"]
            assert stress["scale"]["n"] == data["n"]
            for key in ("within_output", "within_hidden"):
                assert stress[key] == pytest.approx(np.mean(stress["by_grade"][key]))
        clean = {
            k: np.mean([r["validation"][k] for r in train["runs"]])
            for k in train["mean_validation"]
        }
        assert clean == pytest.approx(train["mean_validation"])
        expected = means(clean, row["runs"])
        for k in (
            "hidden_probe",
            "output_probe",
            "adversary",
            "probe_gap",
            "within_output",
            "within_hidden",
        ):
            expected[k] = np.mean([r[k] for r in row["runs"]])
        assert expected == pytest.approx(row["mean"])
        assert all(row[k] == value for k, value in assess(name, methods).items())
        assert set(row["paired_delta_95"]) == set(row["references"])
        for intervals in row["paired_delta_95"].values():
            assert "adversary" not in intervals and "probe_gap" not in intervals
            assert all(
                np.isfinite([a, b]).all() and a <= b for a, b in intervals.values()
            )
    assert choose(methods) == data["selection"]
