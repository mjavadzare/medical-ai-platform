"""Validate external risk results from aggregate, versioned files."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    return json.loads((ROOT / "risk_kd" / (name + ".json")).read_text(encoding="utf8"))


def rows(study):
    with (ROOT / study / "runs.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_replay_and_risk_result():
    runs = rows("risk_kd")
    assert len(runs) == 4 * 17 * 4 * 5
    new = read("training")["config"]["limits"]
    assert [r for r in runs if r["arm"] not in new] == rows("domain_kd")
    result = read("comparison")
    assert result["config"] == read("training")["config"]
    assert result["miss_margin"] == 0.02
    sites = result["sites"]
    assert result["passes"] == all(
        sites[s]["checks"]["passes"] for s in ("eyepacs", "tianjin")
    )
    for site, block in sites.items():
        arms = block["outcomes"]
        n = block["sample"]["patients"]
        assert block["budget"] == n - n * 4 // 5
        for arm, out in arms.items():
            if arm in result["config"]["limits"]:
                assert out["dino"] == arms["combined"]["dino"]
            for method in ("atto", "patient", "direct", "dino"):
                subset = [
                    r
                    for r in runs
                    if (r["site"], r["arm"], r["method"]) == (site, arm, method)
                ]
                assert sorted(int(r["seed"]) for r in subset) == [10, 20, 30, 40, 50]
                for key, value in out[method].items():
                    assert np.mean([float(r[key]) for r in subset]) == pytest.approx(
                        value
                    )
                assert out[method]["dino_patients"] == {"atto": 0, "dino": n}.get(
                    method, block["budget"]
                )
                assert out[method]["patient_cost"] == pytest.approx(
                    out[method]["patient_error"] + 4 * out[method]["patient_misses"] / n
                )
            for name in ("severe_brier", "severe_ece"):
                assert 0 <= out["transfer"][name] <= 1
        for method, diffs in block["joint_minus_combined"].items():
            for key, v in diffs.items():
                assert v["draws"] == 2000
                assert np.mean(v["per_seed"]) == pytest.approx(v["delta"])
                grades = block["sample"]["patient_grades"]
                k, denom = {
                    "severe_miss_rate": ("patient_misses", sum(grades[3:])),
                    "overcall_rate": ("patient_overcalls", sum(grades[:3])),
                }.get(key, (key, 1))
                assert v["delta"] == pytest.approx(
                    (arms["joint"][method][k] - arms["combined"][method][k]) / denom
                )
        primary = block["joint_minus_combined"]["atto"]
        passed = (
            primary["overcall_rate"]["ci95"][1] < 0
            and primary["severe_miss_rate"]["ci95"][1] <= 0.02
        )
        assert block["checks"]["passes"] == passed


def test_changes_reconstruct_both_error_counts():
    report = read("comparison")
    changes = read("transitions")
    assert changes["post_hoc"] is True
    for site, block in report["sites"].items():
        for arm in report["config"]["limits"]:
            for k, metric in (
                ("overcall_rate", "patient_overcalls"),
                ("severe_miss_rate", "patient_misses"),
            ):
                entry = changes["sites"][site][arm][k]
                for name, key in (("combined", "fixed"), (arm, "introduced")):
                    assert entry[key] + entry["unchanged_errors"] == pytest.approx(
                        block["outcomes"][name]["atto"][metric]
                    )
                if arm == "joint":
                    assert entry["ci95"] == pytest.approx(
                        block["joint_minus_combined"]["atto"][k]["ci95"]
                    )
