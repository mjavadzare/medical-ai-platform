"""Audit committed counts against old cascades without local patient data."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"
OUT = ROOT / "asymmetric_cascade"


def test_all_outcomes_from_counts_and_controls():
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    assert report["capacity"] == 20 and report["draws"] == 2000
    old = {}
    with (ROOT / "risk_cascade" / "runs.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["method"] in {"agreement", "projected", "confidence", "constrained"}:
                old[
                    tuple(r[k] for k in ("site", "budget", "seed", "repeat", "method"))
                ] = r
    assert len(old) == report["replayed"] == 1680
    groups = defaultdict(dict)
    with (OUT / "runs.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            site, budget, seed, repeat, method = key = tuple(
                r.pop(k) for k in ("site", "budget", "seed", "repeat", "method")
            )
            rows = groups[site, budget, method]
            pair = (int(seed), int(repeat))
            assert pair not in rows
            m = {k: float(v) for k, v in r.items()}
            rows[pair] = m
            cells = [[int(r[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
            counts = report["sites"][site]["counts"]
            assert list(map(sum, cells)) == counts
            if key in old:
                prior = old.pop(key)
                assert all(
                    prior[f"n{i}{j}"] == r[f"n{i}{j}"]
                    for i in range(5)
                    for j in range(5)
                )
            n = sum(counts)
            assert m["referrals"] == (n + 4) // 5 and m["replaced"] == 0
            for k, loss in report["losses"].items():
                assert m[k] == pytest.approx(
                    sum(cells[i][j] * loss[i][j] for i in range(5) for j in range(5))
                    / n
                )
            missed = sum(sum(row[:3]) for row in cells[3:])
            wrong = n - sum(cells[i][i] for i in range(5))
            assert m["patient_cost"] == pytest.approx((wrong + 4 * missed) / n)
            assert m["zero_recall"] == pytest.approx(cells[0][0] / counts[0])
            assert m["false_zero"] == pytest.approx(
                sum(v[0] for v in cells[1:]) / sum(counts[1:])
            )
            assert m["severe_to_zero"] == pytest.approx(
                sum(v[0] for v in cells[3:]) / sum(counts[3:])
            )
            base = groups[site, "0", "constrained"][int(seed), -1]
            assert m["severe_miss_rate"] == base["severe_miss_rate"]
            assert m["severe_to_zero"] >= base["severe_to_zero"]
    assert not old
    passed = []
    for site, b in report["sites"].items():
        assert b["budgets"].keys() == (
            {"50"} if site == "tianjin_strict" else {"50", "200"}
        )
        for budget, block in {
            "0": {"methods": {"constrained": b["reference"]}, "selection": {}},
            **b["budgets"],
        }.items():
            if budget != "0":
                assert block["selection"].keys() == {
                    "selected",
                    "old_loss",
                    "no_severe_guard",
                    "no_veto",
                }
                assert block["methods"].keys() == block["selection"].keys() | {
                    "agreement",
                    "projected",
                    "confidence",
                    "entropy",
                }
            for k, v in block["selection"].items():
                assert sum(v["policies"].values()) == 250
                if k != "no_severe_guard":
                    assert v["no_severe"] <= v["policies"].get("reference", 0)
                assert 1 <= v["mean_frontier"] <= v["mean_feasible"] <= 21
            for method, stats in block["methods"].items():
                runs = groups.pop((site, budget, method))
                assert set(runs) == {
                    (s, r)
                    for s in (10, 20, 30, 40, 50)
                    for r in ([-1] if budget == "0" else range(10))
                }
                for k, v in stats.items():
                    if k != "confusion":
                        assert v == pytest.approx(mean(row[k] for row in runs.values()))
                for i, cells in enumerate(stats["confusion"]):
                    for j, n in enumerate(cells):
                        assert n == pytest.approx(
                            mean(row[f"n{i}{j}"] for row in runs.values())
                        )
        if site.endswith("_strict"):
            assert "paired" not in b
            continue
        p = b["paired"]
        for k, v in p.items():
            assert v["delta"] == pytest.approx(
                b["budgets"]["200"]["methods"]["selected"][k] - b["reference"][k]
            )
        success = (
            p["asymmetric"]["ci95"][1] < 0
            and p["zero_recall"]["ci95"][0] > 0
            and p["false_zero"]["ci95"][1] <= 0.02
            and p["severe_miss_rate"]["ci95"][1] <= 0
            and p["severe_to_zero"]["ci95"][1] <= 0
        )
        assert b["checks"]["passes"] == success
        passed.append(success)
    assert not groups and len(passed) == 3 and all(passed) == report["passes"]
