"""Check aggregate evidence with no model or patient caches."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "reports" / "severe_rescue"


def test_locked_selection():
    policy = json.loads((OUT / "policy.json").read_text(encoding="utf8"))
    grid = policy["grid"]
    assert len(grid) == 25 and sum(policy["counts"]) == 200
    assert all(choice == grid[0] for choice in policy["choices"].values())
    assert min(r["severe_miss_rate"] for r in grid) == grid[0]["severe_miss_rate"]
    assert grid[0]["weight"] == 0 and grid[0]["threshold"] is None


def test_matched_patients_and_gross_transitions():
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    assert report["draws"] == 2000 and not report["cross_site"]
    with (OUT / "runs.csv").open(encoding="utf8") as stream:
        data = list(csv.DictReader(stream))
    index = {(r["site"], r["method"], int(r["seed"])): r for r in data}
    assert len(index) == len(data) == 6 * 5 * 17
    with (OUT.parent / "grade_zero" / "runs.csv").open(encoding="utf8") as stream:
        old = {
            (r["site"], r["method"], int(r["seed"])): r
            for r in csv.DictReader(stream)
            if r["arm"] == "joint" and r["capacity"] == "20"
        }
    for site, screen in report["sites"].items():
        n = sum(screen["counts"])
        severe = sum(screen["counts"][3:])
        reference = screen["methods"]["constrained"]
        assert reference == screen["methods"]["selected"]
        for method, mean in screen["methods"].items():
            rows = [index[site, method, seed] for seed in range(10, 51, 10)]
            matrices = []
            for row in rows:
                ref = index[site, "constrained", int(row["seed"])]
                m = np.array(
                    [[int(row[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                )
                np.testing.assert_array_equal(m.sum(1), screen["counts"])
                matrices.append(m)
                if method in ("dro", "constrained"):
                    archived = old[site, method, int(row["seed"])]
                    for i, j in np.ndindex(m.shape):
                        assert m[i, j] == float(archived[f"n{i}{j}"])
                assert int(row["referred"]) == {"atto": 0, "dino": n}.get(
                    method, (n + 4) // 5
                )
                misses = m[3:, :3].sum()
                assert misses == pytest.approx(
                    float(ref["severe_miss_rate"]) * severe
                    + int(row["new_misses"])
                    - int(row["saved"])
                )
                assert m[:3, 3:].sum() == pytest.approx(
                    float(ref["overcall_rate"]) * (n - severe)
                    + int(row["new_overcalls"])
                    - int(row["removed_overcalls"])
                )
                if not int(row["promoted"]):
                    assert misses >= int(row["shared_misses"])
                assert (n - m.trace() + 4 * misses) / n == pytest.approx(
                    float(row["patient_cost"])
                )
            np.testing.assert_allclose(mean["confusion"], np.mean(matrices, axis=0))
            for key, val in mean.items():
                if key != "confusion":
                    assert val == pytest.approx(np.mean([float(r[key]) for r in rows]))
        assert set(screen["paired_vs_constrained"]) == set(screen["methods"]) - {
            "atto",
            "dino",
            "constrained",
        }
        for name, metrics in screen["paired_vs_constrained"].items():
            for key, d in metrics.items():
                assert d["delta"] == pytest.approx(
                    screen["methods"][name][key] - reference[key]
                )
                assert d["ci95"][0] <= d["ci95"][1]
                if name == "selected":
                    assert d["ci95"] == [0, 0]
