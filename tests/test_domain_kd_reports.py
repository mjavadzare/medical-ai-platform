"""Check aggregate KD results independently of the local images and weights."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "domain_kd"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def test_teacher_and_student_audit():
    source = read("teacher")
    assert source["shape"] == [5, 200, 4, 3, 5]
    assert source["fits"] == 25
    assert source["key"]["folds"] == read("../disagreement/crossfit")["key"]
    assert source["key"]["features"] == read("../robust_grading/features")["features"]
    report = read("training")
    assert report["teacher"] == source
    assert report["config"] == read("comparison")["config"]
    runs = report["runs"]
    assert len(runs) == len({r["weights"] for r in runs.values()}) == 35
    assert report["replayed"] == 5
    assert len({(r["mean"], r["scale"]) for r in runs.values()}) == 1


@pytest.mark.parametrize("source", ["eyepacs", "tianjin"])
def test_matches_controls_and_per_seed_results(source):
    report = read("comparison")
    with (ROOT / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 * 12 * 4 * 5
    previous = read("../encoder_specific/" + source)["sites"]
    for site, prior in previous.items():
        block = report["sites"][site]
        assert block["sample"] == prior["sample"]
        n = block["sample"]["patients"]
        q = block["budget"] / n
        outcomes = block["outcomes"]
        assert set(outcomes) == set(report["config"]["arms"]) | {
            "specific",
            "original",
            "consistent",
            "geometry",
            "interpolation",
        }
        for arm, v in outcomes.items():
            for method in ("atto", "patient", "direct", "dino"):
                m = v[method]
                if arm in prior["outcomes"]:
                    assert m == prior["outcomes"][arm][method]
                else:
                    assert v["dino"] == outcomes["specific"]["dino"]
                group = [
                    r
                    for r in rows
                    if (r["site"], r["arm"], r["method"]) == (site, arm, method)
                ]
                assert sorted(int(r["seed"]) for r in group) == [10, 20, 30, 40, 50]
                for k, value in m.items():
                    assert np.mean([float(r[k]) for r in group]) == pytest.approx(value)
                assert m["patient_cost"] == pytest.approx(
                    m["patient_error"] + 4 * m["patient_misses"] / n
                )
                assert m["dino_patients"] == {"atto": 0, "dino": n}.get(
                    method, block["budget"]
                )
            assert v["uniform_cost"] == pytest.approx(
                (1 - q) * v["atto"]["patient_cost"] + q * v["dino"]["patient_cost"]
            )
            t = v["transfer"]
            assert 0 <= t["both_zero_correct"] <= t["teacher_zero_correct"]
            assert t["teacher_zero_correct"] == pytest.approx(
                v["dino"]["zero_recall"] * block["sample"]["patient_grades"][0]
            )
            assert 0 <= t["brier"] <= 2
        for method, diffs in block["combined_minus_specific"].items():
            for k, metric in diffs.items():
                assert metric["draws"] == 2000
                assert np.mean(metric["per_seed"]) == pytest.approx(metric["delta"])
                key, denom = k, 1
                grades = block["sample"]["patient_grades"]
                if k == "severe_miss_rate":
                    key, denom = "patient_misses", sum(grades[3:])
                if k == "overcall_rate":
                    key, denom = "patient_overcalls", sum(grades[:3])
                a, b = [outcomes[arm][method][key] for arm in ("combined", "specific")]
                assert metric["delta"] == pytest.approx((a - b) / denom)
