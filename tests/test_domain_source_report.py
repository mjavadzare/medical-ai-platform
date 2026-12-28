"""Audit the locked source trial using only versioned aggregate files."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training.train_foundation import OUTPUT


def test_source_report_matches_prior_and_locked_design():
    prior = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    study = dg.read_source(prior["split_sha256"])
    assert study["n_val"] == 560 and study["n_train"] == 2229
    assert study["counts"] == prior["counts"]
    ranks = {"identity": 0, "width": 5, "views": 10, "joint": 15, "random": 15}
    for name, encoder, projection, recipe in dg.design():
        row = study["methods"][name]
        key = row["spec"]["key"]
        assert key["split"] == "train" and key["view"] == "original"
        assert key["split_sha256"] == prior["split_sha256"]
        assert row["spec"] == dg.spec(key, encoder, projection, recipe)
        assert row["rank"] == ranks[projection]
        assert [r["seed"] for r in row["runs"]] == list(dg.SEEDS)
        for run in row["runs"]:
            for k in (2, 3):
                assert 0 <= run["cutoffs"][str(k)] <= 1
                assert 0.95 <= run["operating"][f"specificity{k}"] <= 1
        for metric, value in row["mean"].items():
            assert value == pytest.approx(
                np.mean([r["metrics"][metric] for r in row["runs"]])
            )
            if name in dg.CONTROLS:
                assert value == pytest.approx(
                    prior["methods"][dg.CONTROLS[name]]["mean"][metric], abs=1e-12
                )
