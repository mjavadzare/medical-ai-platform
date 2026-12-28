"""Reconstruct reported rates and check frozen choices without local images."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import fit_selective as prior
from modules.diabetic_retinopathy.evaluation.compare_conformal import (
    check_prior,
    intervals,
    policies,
    rows,
)
from modules.diabetic_retinopathy.evaluation.fit_conformal import OUTPUT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_source_bounds():
    locks = read(OUTPUT / "locks.json")
    assert locks["groups"] == read(prior.OUTPUT / "locks.json")["groups"]
    assert locks["family"] == cp.GRID * len(cp.RULES)
    for spec in locks["methods"].values():
        for record in spec["risk"].values():
            for row in record["grid"]:
                expected = cp.upper(
                    row["errors"], row["kept"], cp.DELTA / locks["family"]
                )
                # Inverse beta and interval solvers can differ across SciPy builds.
                if expected is None:
                    assert row["upper"] is None
                else:
                    assert row["upper"] == pytest.approx(expected, abs=1e-12)
            for budget, idx in record["chosen"].items():
                eligible = [
                    i
                    for i, r in enumerate(record["grid"])
                    if r["kept"] and r["upper"] <= int(budget) / 100
                ]
                assert idx == max(
                    eligible, key=lambda i: record["grid"][i]["kept"], default=None
                )
        for level, row in spec["severe"].items():
            assert row["n"] == 35
            assert row["corrected"] == (row["missed"] + 1) / (row["n"] + 1)
            assert row["corrected"] <= int(level) / 100 or row["fallback"]


def test_external_reports():
    data = read(OUTPUT / "comparison.json")
    original = read(prior.OUTPUT / "comparison.json")
    assert data["split_sha256"] == original["split_sha256"]
    assert set(data["targets"]) == set(original["targets"])
    for t, entry in data["targets"].items():
        old = original["targets"][t]
        assert entry["audit"] == old["audit"]
        counts = np.array(entry["audit"]["clean_grades"])
        expected_ci = intervals(entry["models"][data["primary"]]["static"])
        assert entry["interval_95"].keys() == expected_ci.keys()
        for key, bounds in expected_ci.items():
            assert entry["interval_95"][key] == pytest.approx(bounds, abs=1e-12)
        assert set(entry["models"]) == set(old["methods"])
        for name, arms in entry["models"].items():
            assert set(arms) == set(old["methods"][name])
            for method, arm in arms.items():
                check_prior(arm, old["methods"][name][method])
                n = arm["orders"] * counts.sum()
                for family, _, _, r in policies(arm):
                    assert r["n"] == n
                    assert sum(r["referred_by_grade"]) + r["kept"] == n
                    assert r["coverage"] == pytest.approx(r["kept"] / n)
                    assert r["severe"] == counts[3:].sum() * arm["orders"]
                    assert r["miss_fraction"] == pytest.approx(
                        r["kept_misses"] / r["severe"]
                    )
                    if r["kept"]:
                        assert r["risk"] == pytest.approx(r["kept_errors"] / r["kept"])
                    else:
                        assert r["risk"] is None
                    if family == "sets":
                        assert r["kept"] <= r["singletons"] <= n - r["empty"]
                        assert r["set_coverage"] == pytest.approx(
                            np.average(r["by_grade"], weights=counts)
                        )
                        assert r["hits"] == pytest.approx(n * r["set_coverage"])
                for values in arm["sets"].values():
                    for metric in ("hits", "mean_size"):
                        assert np.all(
                            np.diff([values[str(c)][metric] for c in cp.COVERAGES]) >= 0
                        )
    expected = list(rows(data["targets"]))
    assert len(expected) == 1800
    with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: str(v) if v is not None else "" for k, v in r.items()} for r in expected
        ]
