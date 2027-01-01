"""Audit the public joint fusion results without loading any patient records."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "joint_fusion"
MAIN = ("eyepacs", "tianjin", "odir")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def test_matched_views_and_training():
    report = read("training.json")
    views = read("views.json")
    old = read("../counterfactual/views.json")["banks"]
    assert report["inputs"]["train"] == views["sites"]["train"]
    assert report["inputs"]["views"] == views["config"]
    for site in MAIN:
        assert views["sites"][site]["index"] == old[site]["hashes"]["index"]
        assert views["sites"][site]["local"] == old[site]["hashes"]["changed"]
    assert set(report["arms"]) == {"equal", "gate", "equal_cf", "joint"}
    assert len(report["models"]) == 20
    assert all("held" in v for v in report["models"].values())
    for name, queues in report["arms"].items():
        for record in queues.values():
            base, row = record["baseline"], record["selected"]
            assert row["feasible"] and row["patient_cost"] <= base["patient_cost"]
            assert row["overcall_rate"] <= base["overcall_rate"] + 0.02 + 1e-12
            assert row["severe_to_zero"] <= base["severe_to_zero"]
        runs = report["stress"][name]
        assert len(runs) == 5
        for run in runs:
            assert run["clean"]["positive_drift"] == 0
            for values in run.values():
                assert values["macro_ap"] == pytest.approx(np.mean(values["ap"]))


def test_all_patient_decisions():
    report = read("comparison.json")
    old = read("../counterfactual/comparison.json")["sites"]
    assert report["primary"] == "joint" and report["draws"] == 2000
    assert report["shared_cutoff"] == 0.35
    assert set(report["sites"]) == set(old)
    with (ROOT / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    index = {(r["site"], r["method"], int(r["seed"])): r for r in rows}
    assert len(index) == len(rows) == 6 * 57 * 5
    for site, r in report["sites"].items():
        methods = r["methods"]
        assert r["counts"] == old[site]["counts"]
        assert all(methods[k] == v for k, v in old[site]["methods"].items())
        n = sum(r["counts"])
        severe = sum(r["counts"][3:])
        for method, summary in methods.items():
            runs = [index[site, method, seed] for seed in range(10, 51, 10)]
            for key in (
                "patient_cost",
                "severe_miss_rate",
                "overcall_rate",
                "severe_to_zero",
            ):
                assert summary[key] == pytest.approx(
                    np.mean([float(row[key]) for row in runs])
                )
            for row in runs:
                a = np.array(
                    [[int(row[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                )
                np.testing.assert_array_equal(a.sum(1), r["counts"])
                assert int(row["referred"]) == (n + 4) // 5
                misses = a[3:, :3].sum()
                assert misses == pytest.approx(severe * float(row["severe_miss_rate"]))
                assert a[3:, 0].sum() == pytest.approx(
                    severe * float(row["severe_to_zero"])
                )
                assert a[:3, 3:].sum() == pytest.approx(
                    (n - severe) * float(row["overcall_rate"])
                )
                assert n - a.trace() + 4 * misses == pytest.approx(
                    n * float(row["patient_cost"])
                )
        for ref in ("fusion", "constrained"):
            diffs = r["paired_vs_" + ref]
            for key, d in (diffs["joint"] if ref == "constrained" else diffs).items():
                assert d["delta"] == pytest.approx(
                    methods["joint"][key] - methods[ref][key]
                )
                assert d["ci95"][0] <= d["ci95"][1]
        if site in MAIN:
            for mode in ("both", "local", "global"):
                stress = r["compound"][mode]
                for v in stress.values():
                    assert v["sample"] == 64
                    assert v["delta"] == pytest.approx(
                        v["mae"] - stress["fusion"]["mae"], abs=1e-7
                    )
                    assert v["vs_consistent"] == pytest.approx(
                        v["mae"] - stress["consistent"]["mae"], abs=1e-7
                    )
            for k in ("fusion", "consistent"):
                assert r["compound"]["local"][k]["mae"] == pytest.approx(
                    old[site]["compound"][k]["mae"]
                )
        else:
            assert "compound" not in r
    assert report["cross_site"] == all(report["sites"][k]["promising"] for k in MAIN)
