"""Recompute group risks, historical contrasts and decision rules from public aggregates."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "dro_defer"
BANDS = ("normal_cost", "intermediate_cost", "severe_cost")
SITES = ("eyepacs", "tianjin", "odir")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def test_source_minimax_selection_and_baselines():
    record = read("policies.json")
    assert record["source_counts"] == [51, 85, 64]
    previous = read("../risk_defer/routers.json")
    assert record["config"]["prior"] == previous["config"]
    grid = record["config"]["grid"]
    assert len(grid) == len(set(map(tuple, grid))) == 115
    for arm, policies in record["policies"].items():
        for cap, block in policies.items():
            old = previous["students"][arm]["budgets"][cap]
            assert old["selected"] == block["constrained"]["rates"]
            assert block["dro"]["worst"] <= block["mean_grid"]["worst"]
            assert block["mean_grid"]["rates"][0] <= block["dro"]["rates"][0]
            assert (block["feasible_pairs"] > 0) == (block["shortfall"] == 0)
            for method in ("dro", "mean_grid"):
                selected = block[method]
                assert selected["weights"] in grid
                assert selected["worst"] == max(map(max, selected["field_costs"]))
                _, over, miss = selected["rates"]
                expected = max(0, over - old["patient"][1] + 0.01) + max(
                    0, miss - old["patient"][2]
                )
                assert expected == pytest.approx(block["shortfall"], abs=1e-11)


def test_replay_and_aggregate_every_screen():
    results = read("comparison.json")
    audit = read("audit.json")
    assert audit["inventory"] == {"ids": 3358, "complete": 3034, "eligible": 1678}
    assert results["primary"] == "joint" and results["draws"] == 2000
    assert set(results["sites"]) == {
        s + suffix for s in SITES for suffix in ("", "_strict")
    }
    indexed = defaultdict(dict)

    def key(r):
        return (r["site"], r["arm"], r["capacity"], r["method"])

    with (ROOT / "runs.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            arm = indexed[key(row)]
            assert row["seed"] not in arm
            arm[row["seed"]] = row
    assert len(indexed) == 6 * (3 * 4 + 2 * (4 * 8 + 2))
    with (ROOT.parent / "risk_defer/runs.csv").open(encoding="utf8") as f:
        old = list(csv.DictReader(f))
    assert len(old) == results["replayed"] == 1280
    for row in old:
        assert row.items() <= indexed[key(row)][row["seed"]].items()

    for site, block in results["sites"].items():
        if site.startswith("odir"):
            assert (
                block["sample"]
                == audit["strict" if site.endswith("_strict") else "primary"]
            )
        n = block["sample"]["patients"]
        y = block["sample"]["patient_grades"]
        counts = (y[0], sum(y[1:3]), sum(y[3:]))
        for arm, item in block["outcomes"].items():
            for cap, methods in item["rates"].items():
                for method, values in methods.items():
                    rows = indexed.pop((site, arm, cap, method))
                    assert set(rows) == {"10", "20", "30", "40", "50"}
                    for name, value in values.items():
                        if name == "worst":
                            assert value == max(values[k] for k in BANDS)
                        elif value is None:
                            assert name == "retained_error" and method == "dino"
                        else:
                            assert value == pytest.approx(
                                mean(float(r[name]) for r in rows.values())
                            )
                    assert values["dino_patients"] == (n * int(cap) + 99) // 100
                    assert values["patient_cost"] == pytest.approx(
                        sum(values[k] * c for k, c in zip(BANDS, counts, strict=True))
                        / n
                    )
                    assert values["severe_miss_rate"] == pytest.approx(
                        values["patient_misses"] / counts[-1]
                    )
                    assert values["overcall_rate"] == pytest.approx(
                        values["patient_overcalls"] / (n - counts[-1])
                    )
            if arm in ("combined", "joint"):
                rates = item["rates"]["20"]
                delta = item["paired_20"]
                for k, v in delta.items():
                    assert v["delta"] == pytest.approx(
                        rates["dro"][k] - rates["constrained"][k]
                    )
                    assert v["ci95"][0] <= v["ci95"][1]
                assert item["checks"]["passes"] == (
                    delta["worst"]["ci95"][1] < 0
                    and delta["severe_miss_rate"]["ci95"][1] <= 0.02
                    and delta["patient_cost"]["delta"] <= 0
                )
                if site.startswith("odir") and arm == "joint":
                    history = item["historical_20"]
                    for k, v in history["constrained_minus_patient"].items():
                        assert v["delta"] == pytest.approx(
                            rates["constrained"][k] - rates["patient"][k]
                        )
    assert not indexed
    assert results["passes"] == all(
        results["sites"][s]["outcomes"]["joint"]["checks"]["passes"] for s in SITES
    )
