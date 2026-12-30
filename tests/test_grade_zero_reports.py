"""Check every confusion matrix and prior decision from public aggregates."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "grade_zero"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def rows(path):
    with (ROOT / path).open(encoding="utf8") as stream:
        data = list(csv.DictReader(stream))
    indexed = {
        (r["site"], r["arm"], r["capacity"], r["method"], r["seed"]): r for r in data
    }
    assert len(indexed) == len(data) == 2400
    return indexed


def test_rebuild_all_matrices_and_grade_zero_recall():
    report = read("comparison.json")
    old = rows("../dro_defer/runs.csv")
    current = rows("runs.csv")
    assert old.keys() == current.keys() and report["replayed"] == len(old)
    means = defaultdict(list)
    for key, r in current.items():
        site, arm, cap, method, seed = key
        a = np.array([[float(r[f"n{i}{j}"]) for j in range(5)] for i in range(5)])
        n = np.array(report["sites"][site]["counts"])
        np.testing.assert_allclose(a.sum(1), n, atol=1e-8)
        assert a.min() >= 0
        error = n.sum() - a.trace()
        miss = a[3:, :3].sum()
        assert float(r["zero_to_severe"]) == pytest.approx(a[0, 3:].sum() / n[0])
        assert float(r["false_zero"]) == pytest.approx(a[1:, 0].sum() / n[1:].sum())
        assert float(r["zero_error_share"]) == pytest.approx((n[0] - a[0, 0]) / error)
        assert float(r["zero_recall"]) == pytest.approx(a[0, 0] / n[0])
        assert float(r["patient_cost"]) == pytest.approx((error + 4 * miss) / n.sum())
        for k in ("patient_cost", "zero_recall", "patient_error", "severe_miss_rate"):
            assert float(r[k]) == pytest.approx(float(old[key][k]))
        atto = old[site, arm, "0", "atto", seed]
        assert (float(r["zero_rescued"]) - float(r["zero_lost"])) == pytest.approx(
            a[0, 0] - float(atto["zero_recall"]) * n[0], abs=1e-8
        )
        if cap in ("0", "20", "100"):
            means[site, arm, method].append(a)
    for (site, arm, method), matrices in means.items():
        assert len(matrices) == 5
        result = report["sites"][site]["arms"][arm]["methods"][method]
        np.testing.assert_allclose(np.mean(matrices, axis=0), result["confusion"])
        if method != "uniform":
            assert result["zero_recall"] + result["patient_wrong_eyes_zero"] + result[
                "patient_wrong_eye_warning"
            ] == pytest.approx(1)


def test_threshold_freeze_guard_and_paired_deltas():
    threshold = read("threshold.json")
    grid = threshold["grid"]
    factors = [1, 2, 4, 8, 16, 32]
    assert threshold["patients"] == 200 and threshold["simulations"] == 10
    assert threshold["limit"] == pytest.approx(grid["1"]["false_zero"] + 0.02)
    chosen = max(
        (f for f in factors if grid[str(f)]["false_zero"] <= threshold["limit"]),
        key=lambda f: grid[str(f)]["macro_recall"],
    )
    report = read("comparison.json")
    assert chosen == threshold["factor"] == report["factor"] and report["draws"] == 2000
    oracle = read("../oracle_defer/comparison.json")["sites"]
    for site, block in report["sites"].items():
        joint = block["arms"]["joint"]
        both = oracle[site]["joint"]["profiles"]["0"]
        assert joint["free_zero_recall"] == pytest.approx(1 - both["free_error"])
        base = joint["methods"]["constrained"]
        for mode, sweep in joint["sweep"].items():
            np.testing.assert_allclose(sweep["1"]["confusion"], base["confusion"])
            for f in factors:
                entry = sweep[str(f)]
                assert (
                    entry["false_zero"] >= base["false_zero"]
                    and entry["zero_recall"] >= base["zero_recall"]
                )
                if mode == "guarded":
                    np.testing.assert_allclose(
                        np.array(entry["confusion"])[:, 3:],
                        np.array(base["confusion"])[:, 3:],
                    )
                    assert entry["severe_miss_rate"] == base["severe_miss_rate"]
        comparisons = {
            "original": block["arms"]["original"]["methods"]["patient"],
            "guarded": joint["sweep"]["guarded"][str(chosen)],
            **joint["methods"],
        }
        for name, metrics in block["paired"].items():
            candidate, reference = name.split("_minus_")
            for key, stats in metrics.items():
                assert stats["delta"] == pytest.approx(
                    comparisons[candidate][key] - comparisons[reference][key]
                )
                assert stats["ci95"][0] <= stats["ci95"][1]


def test_validation_field_and_screen_consistency():
    shift = read("shift.json")
    assert shift["external"].keys() == read("comparison.json")["sites"].keys()
    assert set(shift["validation"]) == {
        "original",
        "shrink",
        "resample",
        "contrast",
        "combined",
    }
    assert sum(shift["source_counts"]) == 100
    for block in shift["validation"].values():
        assert set(block) == {"1", "2"}
        for field in block.values():
            for row in field["methods"].values():
                np.testing.assert_allclose(
                    np.array(row["confusion"]).sum(1), shift["source_counts"]
                )
                assert 0 <= row["auc"] <= 1
    for block in shift["external"].values():
        for axes in block.values():
            for v in axes.values():
                assert 0 <= v["axis_auc"] <= 1
                assert abs(v["toward_nonzero"]) <= v["zero_shift"] + 1e-10
