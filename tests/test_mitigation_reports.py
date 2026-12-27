"""Cross-check the published comparison without images or checkpoints."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_mitigation import means, qualifies
from modules.diabetic_retinopathy.training.frame_features import DIGEST, partitions
from modules.diabetic_retinopathy.training.mitigation import ARMS, CONFIG, REPORT, SEEDS


def test_report_matches_all_training_runs():
    frames, fingerprint = partitions()
    comparison = json.loads((REPORT / "comparison.json").read_text(encoding="utf-8"))
    assert comparison["partition"] == "val/primary"
    assert comparison["split_sha256"] == fingerprint
    assert comparison["n"] == len(frames["val"])
    assert 0 < comparison["eligible"] <= comparison["n"]
    assert comparison["seeds"] == list(SEEDS)
    assert set(comparison["methods"]) == set(ARMS)
    base = comparison["methods"]["baseline"]["mean"]
    passing = []
    for arm, result in comparison["methods"].items():
        training = json.loads((REPORT / f"{arm}.json").read_text(encoding="utf-8"))
        assert training["arm"] == arm
        assert training["weights_sha256"] == DIGEST
        assert training["split_sha256"] == fingerprint
        assert training["config"] == CONFIG
        assert training["n_train"] == len(frames["train"])
        assert training["n_val"] == len(frames["val"])
        for seed, clean, stress in zip(
            SEEDS, training["runs"], result["runs"], strict=True
        ):
            assert seed == clean["seed"] == stress["seed"]
            assert len(clean["training_loss"]) == CONFIG["epochs"]
            cm = np.array(clean["validation"]["confusion"])
            np.testing.assert_array_equal(
                cm.sum(1), np.bincount(frames["val"].diagnosis)
            )
            assert (
                stress["gray_32"]["n"]
                == stress["gray_96"]["n"]
                == comparison["eligible"]
            )
            assert stress["scale"]["n"] == comparison["n"]
        averages = {
            key: np.mean([r["validation"][key] for r in training["runs"]])
            for key in ("macro_f1", "auroc", "qwk", "ece", "brier")
        }
        assert averages == pytest.approx(training["mean_validation"])
        assert means(averages, result["runs"]) == pytest.approx(result["mean"])
        if arm != "baseline":
            assert result["qualifies"] == qualifies(result["mean"], base)
            if result["qualifies"]:
                passing.append(arm)
    passing.sort(key=lambda arm: comparison["methods"][arm]["mean"]["primary"])
    assert passing == comparison["shortlist"]
    assert (passing or ["baseline"])[0] == comparison["selection"]
