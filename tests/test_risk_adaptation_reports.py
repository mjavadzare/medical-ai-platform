"""Reconstruct selective performance from public repeat counts."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"
OUT = ROOT / "risk_adaptation"
RATES = ("zero_recall", "false_zero", "severe_to_zero")
METHODS = {
    "source_all",
    "source",
    "joint",
    "anchored",
    "projected",
    "fixed",
    "agreement",
    "confidence",
    "severity",
}


def test_aggregate_risk_decisions_and_controls():
    previous = json.loads(
        (ROOT / "label_efficient" / "comparison.json").read_text(encoding="utf8")
    )["sites"]
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    assert report["sites"].keys() == previous.keys()
    assert report["draws"] == 2000 and report["repeats"] == 10
    assert report["false_zero_target"] == 0.1 and report["severe_target"] == 0.05
    buckets = defaultdict(dict)
    with (OUT / "repeats.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            key = (
                row["site"],
                row["encoder"],
                row["budget"] + "_" + row["fit"],
                row["method"],
            )
            r = int(row["repeat"])
            assert r not in buckets[key]
            buckets[key][r] = [
                int(row[k]) for k in ("zero_calls", "false_zeros", "severe_zeros")
            ]
    for site, block in report["sites"].items():
        c = block["counts"]
        assert c == previous[site]["counts"]
        denominators = [c[0], sum(c[1:]), sum(c[3:])]
        assert set(block["encoders"]) == {"dinov3", "convnextv2"}
        for enc, runs in block["encoders"].items():
            expected = {"10_5", "25_12", "50_25"}
            if site != "tianjin_strict":
                expected.update(["100_50", "200_50", "200_100", "200_150"])
            assert set(runs) == expected
            old = previous[site]["encoders"][enc]
            for tag, result in runs.items():
                b, fit = map(int, tag.split("_"))
                assert result["fit"] == fit and result["calibration"] == b - fit
                assert 0 <= result["without_severe"] <= 50
                rank = result["ranking"]
                assert rank["source"]["auc"] == pytest.approx(
                    old["reference"]["source"]["auc"]
                )
                assert result["replayed"] == (100 if str(fit) in old["curves"] else 0)
                if result["replayed"]:
                    for k in ("anchored", "joint"):
                        assert rank[k]["auc"] == pytest.approx(
                            old["curves"][str(fit)]["methods"][k]["auc"]
                        )
                methods = result["methods"]
                assert methods.keys() == METHODS
                for method, m in methods.items():
                    rows = buckets.pop((site, enc, tag, method))
                    assert set(rows) == set(range(10))
                    assert 0 <= m["finite_fits"] <= 50
                    for i, key in enumerate(RATES):
                        rates = [v[i] / denominators[i] for v in rows.values()]
                        assert 0 <= min(rates) <= max(rates) <= 1
                        assert m[key] == pytest.approx(mean(rates))
                        assert m["repeat_sd"][key] == pytest.approx(stdev(rates))
                        if i == 1:
                            assert m["above_10"] == sum(v > 0.1 for v in rates)
                    assert m["call_fraction"] == pytest.approx(
                        mean(v[0] + v[1] for v in rows.values()) / sum(c)
                    )
                    if not m["finite_fits"]:
                        assert m["call_fraction"] == 0
                for stricter, base in [
                    ("agreement", "source"),
                    ("agreement", "projected"),
                    ("severity", "projected"),
                    ("confidence", "projected"),
                ]:
                    for k in RATES:
                        assert methods[stricter][k] <= methods[base][k]
                if (
                    enc == "dinov3"
                    and not site.endswith("_strict")
                    and tag == "200_100"
                ):
                    for k in RATES:
                        pair = result["paired"][k]
                        assert pair["delta"] == pytest.approx(
                            methods["projected"][k] - methods["source_all"][k]
                        )
                        assert -1 <= pair["ci95"][0] <= pair["ci95"][1] <= 1
                else:
                    assert "paired" not in result
    assert not buckets
