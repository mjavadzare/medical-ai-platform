"""Verify specialist effects and queue limits from aggregates without photographs."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "reports" / "lesion_specialist"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def test_training_constraints():
    training = read("training.json")
    regions = read("regions.json")
    assert regions["config"]["sizes"] == [224, 512]
    assert training["inputs"]["region_bank"] == regions["sites"]["train"]["hashes"]
    assert regions["sites"]["train"]["photos"] == 800
    assert len(training["models"]) == 20
    for queues in training["arms"].values():
        for result in queues.values():
            old, chosen = result["baseline"], result["selected"]
            assert chosen["feasible"]
            assert chosen["patient_cost"] <= old["patient_cost"]
            assert chosen["severe_to_zero"] <= old["severe_to_zero"]
            assert chosen["overcall_rate"] <= old["overcall_rate"] + 0.02 + 1e-12
            assert chosen["severe_miss_rate"] <= old["severe_miss_rate"]
            assert result["fixed"]["threshold"] == 0.5
            if chosen["threshold"] is None:
                assert chosen == old


def test_counts_and_paired_replay():
    report = read("comparison.json")
    regions = read("regions.json")["sites"]
    old = read("../severe_rescue/comparison.json")["sites"]
    assert report["draws"] == 2000 and report["primary"] == "complementary"
    assert set(report["sites"]) == set(old) and len(old) == 6
    with (OUT / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    key = {(r["site"], r["method"], int(r["seed"])): r for r in rows}
    assert len(rows) == len(key) == 510
    for site, r in report["sites"].items():
        n = sum(r["counts"])
        high = sum(r["counts"][3:])
        assert r["counts"] == old[site]["counts"]
        assert (
            n
            == regions[site.removesuffix("_strict")][
                "strict" if site.endswith("_strict") else "patients"
            ]
        )
        m = r["methods"]
        for effect, (a, b) in {
            "resolution": ("attention512", "attention224"),
            "attention": ("attention512", "mean512"),
            "weighting": ("complementary", "attention512"),
        }.items():
            contrast = r["auroc_contrasts"][effect]
            assert contrast["delta"] == pytest.approx(
                r["diagnostics"][a]["auroc"] - r["diagnostics"][b]["auroc"]
            )
            assert -1 <= contrast["ci95"][0] <= contrast["ci95"][1] <= 1
        for name, summary in m.items():
            runs = [key[site, name, seed] for seed in range(10, 51, 10)]
            for field, value in summary.items():
                if field != "confusion":
                    assert value == pytest.approx(
                        np.mean([float(v[field]) for v in runs])
                    )
            for i, j in np.ndindex(5, 5):
                assert summary["confusion"][i][j] == pytest.approx(
                    np.mean([int(v[f"n{i}{j}"]) for v in runs])
                )
        for control in ("constrained", "dro", "miss", "combined", "promote_20"):
            for field, val in old[site]["methods"][control].items():
                np.testing.assert_allclose(m[control][field], val, atol=1e-12)
            if control != "constrained":
                for field, delta in old[site]["paired_vs_constrained"][control].items():
                    np.testing.assert_allclose(
                        r["paired_vs_constrained"][control][field]["ci95"],
                        delta["ci95"],
                        atol=1e-12,
                    )
        for arm, stats in r["diagnostics"].items():
            assert stats["shared"] == old[site]["shared_misses"]
            assert (
                stats["reached"] <= stats["shared"]
                and stats["miss_reached"] <= stats["shared"]
            )
            for suffix, queue in (
                ("", "constrained"),
                ("_miss", "miss"),
                ("_fixed", "constrained"),
            ):
                name = arm + suffix
                assert (
                    m[name]["shared_saved"]
                    <= stats["miss_reached" if suffix == "_miss" else "reached"]
                )
                for seed in range(10, 51, 10):
                    row = key[site, name, seed]
                    base = key[site, queue, seed]
                    matrix = np.array(
                        [[int(row[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                    )
                    assert int(row["referred"]) == (n + 4) // 5
                    np.testing.assert_array_equal(matrix.sum(1), r["counts"])
                    saved = int(row["shared_saved"])
                    assert matrix[3:, :3].sum() == pytest.approx(
                        high * float(base["severe_miss_rate"]) - saved
                    )
                    assert matrix[:3, 3:].sum() == pytest.approx(
                        (n - high) * float(base["overcall_rate"])
                        + int(row["specialist_changes"])
                        - saved
                    )
                    assert float(row["severe_to_zero"]) <= float(base["severe_to_zero"])
                    assert float(row["patient_cost"]) == pytest.approx(
                        (n - matrix.trace() + 4 * matrix[3:, :3].sum()) / n
                    )
        for k, metrics in r["paired_vs_constrained"].items():
            for field, delta in metrics.items():
                assert delta["delta"] == pytest.approx(
                    m[k][field] - m["constrained"][field]
                )
                assert delta["ci95"][0] <= delta["ci95"][1]
