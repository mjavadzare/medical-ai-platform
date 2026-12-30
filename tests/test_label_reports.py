"""Audit the published learning curves without access to patient features."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"
OUT = ROOT / "label_efficient"


def test_reconstruct_curves_and_replay_baselines():
    old = json.loads(
        (ROOT / "representation" / "probes.json").read_text(encoding="utf8")
    )["sites"]
    study = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    assert study["sites"].keys() == old.keys()
    assert study["repeats"] == 10 and study["draws"] == 2000
    assert study["budgets"] == [10, 25, 50, 100, 200]
    buckets = defaultdict(dict)
    supports = {}
    with (OUT / "folds.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            site, enc, budget = row["site"], row["encoder"], row["budget"]
            key = (int(row["repeat"]), int(row["fold"]))
            n = int(row["support_zeros"])
            assert 0 <= n <= int(budget)
            assert supports.setdefault((site, budget, key), n) == n
            bucket = buckets[site, enc, budget, row["method"]]
            assert key not in bucket
            bucket[key] = row
    keys = [(r, k) for r in range(10) for k in range(5)]
    for site, block in study["sites"].items():
        counts = block["counts"]
        assert counts == old[site]["counts"]
        assert set(block["encoders"]) == {"convnextv2", "dinov3"}
        for enc, run in block["encoders"].items():
            ref = run["reference"]
            for control in ("source", "local"):
                assert ref[control]["auc"] == pytest.approx(
                    old[site]["probes"][enc]["means"][control]
                )
            assert run["skipped"] == ([100, 200] if site == "tianjin_strict" else [])
            assert sorted(map(int, run["curves"])) + run["skipped"] == study["budgets"]
            if enc == "dinov3" and not site.endswith("_strict"):
                p = run["primary"]
                assert (
                    p["delta"]
                    == run["curves"]["50"]["methods"]["anchored"]["vs_source"]
                )
                assert -1 <= p["ci95"][0] <= p["ci95"][1] <= 1
            else:
                assert "primary" not in run
            for budget, entry in run["curves"].items():
                methods = entry["methods"]
                assert set(methods) == {
                    "joint",
                    "linear",
                    "anchored",
                    "coral",
                    "prototype",
                }
                assert entry["single_class"] == sum(
                    supports[site, budget, k] in (0, int(budget)) for k in keys
                )
                for method, metric in methods.items():
                    rows = buckets.pop((site, enc, budget, method))
                    assert set(rows) == set(keys)
                    aucs = [
                        mean(float(rows[r, k]["auc"]) for k in range(5))
                        for r in range(10)
                    ]
                    assert metric["auc"] == pytest.approx(mean(aucs))
                    assert metric["repeat_sd"] == pytest.approx(stdev(aucs))
                    assert metric["vs_source"] == pytest.approx(
                        mean(aucs) - ref["source"]["auc"]
                    )
                    assert metric["vs_linear"] == pytest.approx(
                        mean(aucs) - methods["linear"]["auc"]
                    )
                    for name, col, n in (
                        ("zero_recall", "zero_calls", counts[0]),
                        ("false_zero", "false_zeros", sum(counts[1:])),
                        ("severe_to_zero", "severe_zeros", sum(counts[3:])),
                    ):
                        assert metric[name] == pytest.approx(
                            sum(float(row[col]) for row in rows.values()) / (10 * n)
                        )
                        assert 0 <= metric[name] <= 1
    assert not buckets
