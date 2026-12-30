"""Check the complete oracle comparison without individual predictions."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "oracle_defer"
REPORT = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
KEY = ("site", "arm", "seed")


def index(name, *fields):
    result = {}
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in (*KEY, *fields))
            assert key not in result
            result[key] = {k: float(v) if v else None for k, v in row.items()}
    return result


def test_profiles_and_workload_limits():
    profiles = index("profiles", "grade")
    bounds = index("bounds", "capacity")
    assert len(bounds) == 330
    for key, p in profiles.items():
        n = p["patients"]
        assert (
            sum(p[k] for k in ("both_correct", "both_wrong", "atto_only", "dino_only"))
            == n
        )
        assert p["same_wrong"] + p["different_wrong"] == p["both_wrong"]
        assert p["beneficial"] + p["neutral"] + p["harmful"] == n
        assert p["free_error"] == pytest.approx(p["both_wrong"] / n)
        assert p["floor"] == pytest.approx(
            (p["both_wrong"] + 4 * p["shared_misses"]) / n
        )
        assert p["saturation"] == pytest.approx(p["beneficial"] / n)
        if key[-1] == "all":
            for k in (
                "patients",
                "both_wrong",
                "rescuable",
                "dino_only",
                "shared_misses",
                "beneficial",
            ):
                assert (
                    sum(
                        profiles.get((*key[:3], str(i)), {}).get(k, 0) for i in range(5)
                    )
                    == p[k]
                )
    for key, b in bounds.items():
        p = profiles[(*key[:3], "all")]
        n = p["patients"]
        k = b["budget"]
        assert k == (n * int(key[-1]) + 99) // 100
        assert b["floor"] == p["floor"]
        assert b["min_error"] <= b["oracle_error"]
        assert b["oracle_cost"] == pytest.approx(
            b["oracle_error"] + 4 * b["oracle_misses"] / n
        )
        assert b["min_overcalls"] <= b["oracle_overcalls"] <= b["max_overcalls"]
        assert b["optional_cost"] == pytest.approx(p["floor"] + b["capacity_loss"])
        assert b["oracle_cost"] == pytest.approx(b["optional_cost"] + b["forced_loss"])
        assert (b["capacity_loss"] > 0) == (k < p["beneficial"])
        assert (b["forced_loss"] > 0) == (k > n - p["harmful"])
        expected = (
            p["both_wrong"]
            + max(0, p["dino_only"] - k)
            + max(0, k - n + p["atto_only"])
        )
        assert b["min_error"] == pytest.approx(expected / n)


def test_all_prior_rows_and_cost_decompositions():
    old = index("../dro_defer/runs", "capacity", "method")
    assert len(old) == REPORT["replayed"] == 2400
    queues = index("queues", "capacity", "method")
    profiles = index("profiles", "grade")
    bounds = index("bounds", "capacity")
    for key, v in old.items():
        p = profiles[(*key[:3], "all")]
        n = p["patients"]
        if key[-1] in ("atto", "dino"):
            assert p[key[-1] + "_cost"] == v["patient_cost"]
            continue
        b = bounds[key[:4]]
        q = queues[key]
        assert q["cost"] == pytest.approx(v["patient_cost"])
        assert q["helped"] + q["harmed"] + q["neutral"] == pytest.approx(b["budget"])
        assert q["cost"] == pytest.approx(
            p["atto_cost"] + (q["added_units"] - q["saved_units"]) / n
        )
        assert q["cost"] >= b["oracle_cost"] - 1e-12
        assert q["error"] >= b["min_error"] - 1e-12
        assert q["misses"] == pytest.approx(
            p["shared_misses"] + p["rescuable"] - q["rescued"] + q["new_misses"]
        )
        assert q["overcalls"] == pytest.approx(
            p["shared_overcalls"]
            + p["overcalls_fixed"]
            - q["removed_overcalls"]
            + q["new_overcalls"]
        )
    assert len(queues) == 2100


def test_public_summary_is_reproducible():
    assert REPORT["primary"] == "joint" and REPORT["reference"] == "constrained"
    assert REPORT["draws"] == 2000
    for name, fields in (
        ("profiles", ["grade"]),
        ("bounds", ["capacity"]),
        ("queues", ["capacity", "method"]),
    ):
        groups = defaultdict(list)
        for (site, arm, _, *suffix), row in index(name, *fields).items():
            groups[site, arm, *suffix].append(row)
        for (site, arm, c, *k), rows in groups.items():
            assert len(rows) == 5
            study = REPORT["sites"][site][arm]
            if name == "profiles":
                block = study["profiles"][c]
            elif name == "bounds":
                block = study["budgets"][c]["bounds"]
            else:
                block = study["budgets"][c]["methods"][k[0]]
                assert block["cost"] == pytest.approx(
                    block["floor"] + block["workload"] + block["gap"]
                )
                assert block["floor_share"] == pytest.approx(
                    block["floor"] / block["cost"]
                )
                assert block["gap_share"] == pytest.approx(block["gap"] / block["cost"])
                if c == "20" and arm == "joint" and k[0] == "constrained":
                    for metric in ("floor", "gap"):
                        paired = study["paired_20"][metric]
                        assert paired["estimate"] == pytest.approx(block[metric])
                        assert 0 <= paired["ci95"][0] <= paired["ci95"][1]
            for field in rows[0]:
                assert block[field] == pytest.approx(mean(r[field] for r in rows))
