"""Reconstruct rates and one-sided limits from aggregate patient counts."""

import json
from math import ceil
from pathlib import Path

import pytest
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1] / "reports"
OUT = ROOT / "severe_validation"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_locked_samples_and_endpoints():
    audit = read(OUT / "audit.json")
    report = read(OUT / "comparison.json")
    costs = read(ROOT / "asymmetric_cascade" / "comparison.json")["losses"][
        "asymmetric"
    ]
    assert report["source"] == audit["sha256"]
    assert report["primary_seed"] == 10 and report["active_seeds"] == [40, 50]
    assert sum(audit["sites"]["workload"]["before"]) == 1500
    assert audit["sites"]["severe"]["before"][:3] == [0, 0, 0]
    assert audit["overlap"]["eyepacs"]["images"] == 5000
    assert {"odir", "tianjin", "within", "aptos"} <= audit["overlap"].keys()
    assert set(report["sites"]) == {
        "workload",
        "severe",
        "workload_strict",
        "severe_strict",
    }
    active = []
    for site, block in report["sites"].items():
        group = site.split("_")[0]
        info = audit["sites"][group]
        counts = block["counts"]
        assert counts == info["strict" if site.endswith("strict") else "primary"]
        assert all(
            a <= b <= c
            for a, b, c in zip(
                info["strict"], info["primary"], info["before"], strict=True
            )
        )
        assert set(block["runs"]) == {"10", "20", "30", "40", "50"}
        for seed, r in block["runs"].items():
            ref = report["sites"]["workload"]["runs"][seed]
            assert (r["threshold"], r["policies"]) == (
                ref["threshold"],
                ref["policies"],
            )
            assert r["policies"]["selected"] == {
                "40": "projected_g1_75",
                "50": "agreement_g1_75",
            }.get(seed, "reference")
            assert ("matched" in r) == (group == "workload")
            for mode in ("fixed", "matched") if group == "workload" else ("fixed",):
                v = r[mode]
                if mode == "matched":
                    assert v["referrals"] == ceil(sum(counts) / 5)
                else:
                    assert 0 <= v["referrals"] <= sum(counts)
                baseline = v["methods"]["constrained"]
                assert set(v["methods"]) == {
                    "constrained",
                    "atto",
                    "dino",
                    "projected",
                    "agreement",
                    "confidence",
                    "selected",
                    "entropy",
                    "no_veto",
                    "no_severe_guard",
                    "old_loss",
                }
                for name, m in v["methods"].items():
                    matrix = m["confusion"]
                    assert list(map(sum, matrix)) == counts
                    assert sum(counts[3:]) == m["n"]
                    assert m["zero"] == sum(a[0] for a in matrix[3:])
                    assert m["miss"] == sum(sum(a[:3]) for a in matrix[3:])
                    assert m["zero"] - baseline["zero"] == m["added"] - m["removed"]
                    for k in ("n", "zero", "miss", "added", "removed"):
                        assert sum(a[k] for a in m["by_grade"].values()) == m[k]
                    if name not in ("atto", "dino"):
                        assert m["miss"] == baseline["miss"] and m["removed"] == 0
                    if name == "selected" and r["policies"]["selected"] == "reference":
                        assert m == baseline
                    if group == "workload":
                        assert m["asymmetric"] == pytest.approx(
                            sum(
                                matrix[i][j] * costs[i][j]
                                for i in range(5)
                                for j in range(5)
                            )
                            / sum(counts)
                        )
                        assert m["zero_recall"] == pytest.approx(
                            matrix[0][0] / counts[0]
                        )
                        assert m["false_zero"] == pytest.approx(
                            sum(a[0] for a in matrix[1:]) / sum(counts[1:])
                        )
                    else:
                        assert "zero_recall" not in m and "patient_cost" not in m
            if site != "severe" or seed not in ("10", "40", "50"):
                assert "risk" not in r
                continue
            risk = r["risk"]
            n = sum(counts)
            assert risk["patients"] == n
            alpha = 0.05 / (3 if seed == "10" else 6)
            assert risk["alpha"] == pytest.approx(alpha)
            outcomes = r["fixed"]["methods"]["selected"]
            for endpoint, limit in (("zero", 0.05), ("miss", 0.20), ("added", 0.01)):
                e = risk["endpoints"][endpoint]
                assert e["limit"] == limit and e["events"] == outcomes[endpoint]
                assert e["rate"] == pytest.approx(e["events"] / n)
                assert binom.cdf(e["events"], n, e["upper"]) == pytest.approx(alpha)
                k = e["maximum"] if e["maximum"] is not None else -1
                assert binom.cdf(k, n, limit) <= alpha < binom.cdf(k + 1, n, limit)
                assert e["passes"] == (e["events"] <= k)
            assert risk["passes"] == all(
                e["passes"] for e in risk["endpoints"].values()
            )
            if seed != "10":
                active.append(risk["passes"])
    assert len(active) == 2 and report["secondary_passes"] == all(active)
