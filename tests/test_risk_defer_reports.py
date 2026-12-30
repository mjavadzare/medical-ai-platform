"""Audit the fitted router and fixed-capacity aggregate studies without patient files."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "risk_defer"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def test_nested_provenance_and_source_limits():
    record = read("crossfit")
    assert (
        record["outer_replays"] == 25
        and record["inner_teachers"] == 125
        and record["students"] == 50
    )
    assert record["key"]["teacher"] == read("../domain_kd/teacher")
    assert record["key"]["config"] == read("../risk_kd/training")["config"]
    assert len(record["key"]["inner_folds"]) == 5
    routers = read("routers")
    assert routers["source"] == record
    for arm in ("combined", "joint"):
        policies = routers["students"][arm]
        assert len(policies["models"]) == 5
        for cap in ("10", "20", "30", "40"):
            b = policies["budgets"][cap]
            assert all(v in routers["config"]["grid"] for v in b["weights"])
            expected = max(0.0, b["selected"][1] - b["patient"][1] + 0.01) + max(
                0.0, b["selected"][2] - b["patient"][2]
            )
            assert b["shortfall"] == pytest.approx(expected, abs=1e-11)
            assert (b["feasible_pairs"] > 0) == (b["shortfall"] == 0)


def test_reconstruct_summary_and_prior_checkpoints():
    report = read("comparison")
    with (ROOT / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1280
    old = read("../risk_kd/comparison")["sites"]
    assert set(report["sites"]) == set(old)
    for site, block in report["sites"].items():
        assert block["sample"] == old[site]["sample"]
        n = block["sample"]["patients"]
        for arm, study in block["outcomes"].items():
            for cap, methods in study["rates"].items():
                budget = (n * int(cap) + 99) // 100
                for method, values in methods.items():
                    selected = [
                        r
                        for r in rows
                        if (r["site"], r["arm"], r["capacity"], r["method"])
                        == (site, arm, cap, method)
                    ]
                    assert sorted(int(r["seed"]) for r in selected) == [
                        10,
                        20,
                        30,
                        40,
                        50,
                    ]
                    for key, value in values.items():
                        if value is None:
                            assert key == "retained_error" and method == "dino"
                        else:
                            assert value == pytest.approx(
                                np.mean([float(r[key]) for r in selected])
                            )
                    assert values["coverage"] == pytest.approx(1 - budget / n)
                    assert values["dino_patients"] == budget
                    assert values["patient_cost"] == pytest.approx(
                        values["patient_error"] + 4 * values["patient_misses"] / n
                    )
                    if method == "uniform":
                        expected = sum(
                            study["rates"][c][k]["patient_cost"] * w
                            for c, k, w in [
                                ("0", "atto", 1 - budget / n),
                                ("100", "dino", budget / n),
                            ]
                        )
                        assert values["patient_cost"] == pytest.approx(expected)
                    if cap in ("0", "20", "100") and method in (
                        "atto",
                        "patient",
                        "direct",
                        "dino",
                    ):
                        for key, value in old[site]["outcomes"][arm][method].items():
                            assert value == pytest.approx(values[key])
            if arm not in ("combined", "joint"):
                continue
            for ref, deltas in study["paired_20"].items():
                for key, item in deltas.items():
                    assert item["draws"] == 2000 and item["delta"] == pytest.approx(
                        np.mean(item["per_seed"])
                    )
                    rates = study["rates"]["20"]
                    grades = block["sample"]["patient_grades"]
                    column, denom = {
                        "overcall_rate": ("patient_overcalls", sum(grades[:3])),
                        "severe_miss_rate": ("patient_misses", sum(grades[3:])),
                    }.get(key, (key, 1))
                    assert item["delta"] == pytest.approx(
                        (rates["constrained"][column] - rates[ref][column]) / denom
                    )
            primary = study["paired_20"]["patient"]
            assert study["checks"]["passes"] == (
                primary["overcall_rate"]["ci95"][1] < 0
                and primary["severe_miss_rate"]["ci95"][1] <= 0.02
            )
    assert report["passes"] == all(
        report["sites"][s]["outcomes"]["combined"]["checks"]["passes"]
        for s in ("eyepacs", "tianjin")
    )
