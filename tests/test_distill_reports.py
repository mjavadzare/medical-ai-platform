"""Verify published metrics, seed alignment and the same-model score control."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_distill as bench


def load():
    return json.loads((bench.OUTPUT / "comparison.json").read_text(encoding="utf-8"))


def test_published_controls():
    result = load()
    ref = bench.study.read(bench.ood_data.OUTPUT / "teacher.json")
    assert ref["audit"] == result["audit"]
    assert result["teacher"]["grading"] == ref["grading"]
    assert result["teacher"]["detection"] == ref["detection"]
    assert result["audit"]["n"] == {
        "train": 2634,
        "aptos": 280,
        "cal": 280,
        "xray": 128,
        "blur": 280,
        "ungradable": 60,
        "messidor2": 216,
        "ddr": 215,
    }
    rows = list(bench.flatten(result))
    assert len(rows) == 75
    with (bench.OUTPUT / "grading.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: str(v) if v is not None else "" for k, v in r.items()} for r in rows
        ]
    for name, sites in bench.summary(rows).items():
        for site, metrics in sites.items():
            assert metrics == pytest.approx(result["means"][name][site], abs=1e-10)
    with pytest.raises(ValueError):
        bench.summary(rows[1:])


def test_frozen_feature_control_and_unchanged_predictions():
    result = load()
    for methods in result["runs"].values():
        assert set(methods) == set(bench.distill.ARMS)
        model = methods["uncertainty"]
        for site, row in model["grading"].items():
            for key in ("macro_f1", "qwk", "brier"):
                assert row[key] == model["confidence_only"][site][key]
        for site, detectors in model["detection"].items():
            assert "transfer" in detectors
            assert detectors["knn"] == methods["hard"]["detection"][site]["knn"]
            for record in detectors.values():
                assert all(np.isfinite(v) and 0 <= v <= 1 for v in record.values())
    assert (
        result["cpu_one_thread"]["dinov3"]["parameters"]
        > result["cpu_one_thread"]["convnextv2"]["parameters"]
    )
