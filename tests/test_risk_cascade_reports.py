"""Verify all final grades, matched capacity and prior controls without patient data."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"
OUT = ROOT / "risk_cascade"
PROTECTED = {
    "agreement",
    "confidence",
    "projected",
    "source_all",
    "severity",
    "dino_agreement",
}


def test_reconstruct_cascades_and_original_queues():
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    prior = json.loads(
        (ROOT / "grade_zero" / "comparison.json").read_text(encoding="utf8")
    )
    assert (
        report["capacity"] == 20 and report["draws"] == 2000 and report["repeats"] == 10
    )
    assert report["sites"].keys() == prior["sites"].keys()
    assert report["factor"] == prior["factor"]
    groups = defaultdict(dict)
    with (OUT / "runs.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            site, tag, method = (row.pop(k) for k in ("site", "budget", "method"))
            pair = (int(row.pop("seed")), int(row.pop("repeat")))
            block = groups[site, tag, method]
            assert pair not in block
            m = {k: float(v) for k, v in row.items()}
            block[pair] = m
            counts = prior["sites"][site]["counts"]
            n = sum(counts)
            assert m["referrals"] == (n + 4) // 5
            assert 0 <= m["exits"] <= n - m["referrals"]
            assert 0 <= m["replaced"] <= m["referrals"]
            matrix = [[m[f"n{i}{j}"] for j in range(5)] for i in range(5)]
            assert list(map(sum, matrix)) == counts
            errors = n - sum(matrix[i][i] for i in range(5))
            miss = sum(sum(v[:3]) for v in matrix[3:])
            assert m["patient_cost"] == pytest.approx((errors + 4 * miss) / n)
            assert m["patient_error"] == pytest.approx(errors / n)
            assert m["zero_recall"] == pytest.approx(matrix[0][0] / counts[0])
            assert m["false_zero"] == pytest.approx(
                sum(r[0] for r in matrix[1:]) / sum(counts[1:])
            )
            assert m["severe_to_zero"] == pytest.approx(
                sum(r[0] for r in matrix[3:]) / sum(counts[3:])
            )
            assert m["severe_miss_rate"] == pytest.approx(miss / sum(counts[3:]))
            if tag != "0":
                base = groups[site, "0", "constrained"][pair[0], -1]
                assert errors == pytest.approx(
                    n * base["patient_error"] + m["new_errors"] - m["corrected"]
                )
                if method in PROTECTED:
                    assert m["replaced"] == 0
                    assert m["severe_miss_rate"] == base["severe_miss_rate"]
                    assert m["severe_to_zero"] >= base["severe_to_zero"]
                    assert m["zero_rescues"] == m["corrected"]
                    for i in range(5):
                        for j in (3, 4):
                            assert m[f"n{i}{j}"] == base[f"n{i}{j}"]
    passed = []
    for site, b in report["sites"].items():
        old = prior["sites"][site]
        assert b["counts"] == old["counts"]
        assert set(b["budgets"]) == (
            {"50"} if site == "tianjin_strict" else {"50", "200"}
        )
        controls = {
            "patient": old["arms"]["original"]["methods"]["patient"],
            "guarded": old["arms"]["joint"]["sweep"]["guarded"][str(report["factor"])],
            **{
                name: old["arms"]["joint"]["methods"][name]
                for name in ("dro", "constrained")
            },
        }
        for k, m in b["reference"].items():
            assert m["confusion"] == controls[k]["confusion"]
        for tag, methods in {"0": b["reference"], **b["budgets"]}.items():
            assert methods.keys() == (
                controls.keys() if tag == "0" else PROTECTED | {"early", "veto"}
            )
            for name, stats in methods.items():
                series = groups.pop((site, tag, name))
                assert set(series) == {
                    (seed, r)
                    for seed in (10, 20, 30, 40, 50)
                    for r in ([-1] if tag == "0" else range(10))
                }
                for k, v in stats.items():
                    if k != "confusion":
                        assert v == pytest.approx(mean(m[k] for m in series.values()))
                for i, row in enumerate(stats["confusion"]):
                    for j, v in enumerate(row):
                        assert v == pytest.approx(
                            mean(m[f"n{i}{j}"] for m in series.values())
                        )
        if site.endswith("_strict"):
            assert "paired" not in b
            continue
        for k, v in b["paired"].items():
            assert v["delta"] == pytest.approx(
                b["budgets"]["200"]["agreement"][k] - b["reference"]["constrained"][k]
            )
        p = b["paired"]
        ok = (
            p["patient_cost"]["ci95"][1] < 0
            and p["zero_recall"]["ci95"][0] > 0
            and p["false_zero"]["ci95"][1] <= 0.02
            and p["severe_miss_rate"]["ci95"][1] <= 0
            and p["severe_to_zero"]["ci95"][1] <= 0
        )
        assert b["checks"]["passes"] == ok
        passed.append(ok)
    assert not groups and report["passes"] == all(passed)
