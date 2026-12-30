"""Reconstruct aggregate endpoints from the committed runs and confusion matrices."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "encoder_specific"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def test_training_provenance():
    runs = read("training")["runs"]
    assert len(runs) == len({v["weights"] for v in runs.values()}) == 20
    for name in ("convnextv2", "dinov3"):
        assert (
            len(
                {(v["mean"], v["scale"]) for k, v in runs.items() if k.startswith(name)}
            )
            == 1
        )
    assert (
        read("training")["features"] == read("../robust_grading/training")["features"]
    )


@pytest.mark.parametrize("source", ["eyepacs", "tianjin"])
def test_patient_only_outcomes(source):
    with (ROOT / (source + ".csv")).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * 10 * 5 * 9
    assert all("eye_" not in key for key in rows[0])
    report = read(source)
    assert set(report["sites"]) == {source, source + "_strict"}
    for site, block in report["sites"].items():
        if source == "tianjin":
            assert (
                block["sample"]
                == read("audit")["strict" if site.endswith("strict") else "primary"]
            )
        n = block["sample"]["patients"]
        assert block["budget"] == n - n * 4 // 5
        assert len(block["outcomes"]) == 10
        for arm, methods in block["outcomes"].items():
            for method, metrics in methods.items():
                if method == "patient_confusion":
                    continue
                selected = [
                    r
                    for r in rows
                    if (r["site"], r["arm"], r["method"]) == (site, arm, method)
                ]
                assert sorted(int(r["seed"]) for r in selected) == sorted(
                    read("training")["config"]["seeds"]
                )
                for key, value in metrics.items():
                    assert np.mean([float(r[key]) for r in selected]) == pytest.approx(
                        value
                    )
                assert metrics["dino_patients"] == {"atto": 0, "dino": n}.get(
                    method, block["budget"]
                )
            matrix = np.array(methods["patient_confusion"])
            np.testing.assert_allclose(matrix.sum(1), block["sample"]["patient_grades"])
            m = methods["patient"]
            assert matrix[3:, :3].sum() == pytest.approx(m["patient_misses"])
            assert matrix[:3, 3:].sum() == pytest.approx(m["patient_overcalls"])
            assert matrix[0, 0] / matrix[0].sum() == pytest.approx(m["zero_recall"])
            assert (n - matrix.trace() + 4 * m["patient_misses"]) / n == pytest.approx(
                m["patient_cost"]
            )
        for ref, metrics in block["specific_minus"].items():
            for key in ("patient_cost", "patient_error", "zero_recall"):
                d = metrics[key]
                assert d["draws"] == 2000
                assert np.mean(d["per_seed"]) == pytest.approx(d["delta"])
                a, b = [block["outcomes"][k]["patient"][key] for k in ("specific", ref)]
                assert a - b == pytest.approx(d["delta"])
