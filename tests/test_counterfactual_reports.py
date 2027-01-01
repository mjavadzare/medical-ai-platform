"""Validate the counterfactual comparisons using only public aggregate files."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "reports" / "counterfactual"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def test_pairs_and_old_localization():
    training = read("training.json")
    old = read("../explicit_lesions/training.json")
    banks = read("views.json")["banks"]
    for split, n in (("train", 52), ("test", 26)):
        assert training["inputs"]["banks"][split] == banks[split]["hashes"]
        for field in ("x", "y"):
            assert (
                banks[split]["hashes"][field]
                == old["inputs"]["masks"]["splits"][split]["hashes"][field]
            )
        for counts in banks[split]["strength_counts"].values():
            assert sum(counts) == n
    assert len(training["models"]) == 15
    for i, label in enumerate(old["inputs"]["masks"]["labels"]):
        np.testing.assert_allclose(
            [r["clean"]["ap"][i] for r in training["stress"]["fusion"]],
            old["localization"][label]["runs"],
            atol=1e-7,
        )
    for runs in training["stress"].values():
        assert len(runs) == 5
        for run in runs:
            assert set(run) == {
                "clean",
                "compound",
                "exposure",
                "jpeg",
                "blur",
                "color",
            }
            assert run["clean"]["positive_drift"] == 0
            for row in run.values():
                assert row["macro_ap"] == pytest.approx(np.mean(row["ap"]))
                assert 0 <= row["positive_drift"] <= 1
    for arms in training["arms"].values():
        for record in arms.values():
            selected = record["selected"]
            assert (
                selected["feasible"]
                and selected["patient_cost"] <= record["baseline"]["patient_cost"]
            )
            assert (
                selected["overcall_rate"]
                <= record["baseline"]["overcall_rate"] + 0.02 + 1e-12
            )


def test_same_patients_and_incremental_effects():
    old = read("../explicit_lesions/comparison.json")["sites"]
    report = read("comparison.json")
    assert report["draws"] == 2000 and report["shared_cutoff"] == 0.35
    assert set(report["sites"]) == set(old)
    with (OUT / "runs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    index = {(r["site"], r["method"], int(r["seed"])): r for r in rows}
    assert len(index) == len(rows) == 6 * 5 * 41
    for site, r in report["sites"].items():
        m = r["methods"]
        n = sum(r["counts"])
        severe = sum(r["counts"][3:])
        assert r["counts"] == old[site]["counts"]
        assert all(m[k] == v for k, v in old[site]["methods"].items())
        assert m["consistent"] == m["constrained"]
        if not site.endswith("_strict"):
            for summary in r["compound"].values():
                assert summary["sample"] == 64
                assert summary["delta"] == pytest.approx(
                    summary["mae"] - r["compound"]["fusion"]["mae"]
                )
        for name, mean in m.items():
            records = [index[site, name, seed] for seed in range(10, 51, 10)]
            for field, value in mean.items():
                if field != "confusion":
                    assert value == pytest.approx(
                        np.mean([float(row[field]) for row in records])
                    )
            for row in records:
                a = np.array(
                    [[int(row[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                )
                np.testing.assert_array_equal(a.sum(1), r["counts"])
                assert int(row["referred"]) == (n + 4) // 5
                assert a[3:, :3].sum() == pytest.approx(
                    severe * float(row["severe_miss_rate"])
                )
                assert a[:3, 3:].sum() == pytest.approx(
                    (n - severe) * float(row["overcall_rate"])
                )
                assert n - a.trace() + 4 * a[3:, :3].sum() == pytest.approx(
                    n * float(row["patient_cost"])
                )
        for name, metrics in {
            **r["paired_shared_cutoff"],
            "consistent": r["paired_vs_fusion"],
        }.items():
            for field, delta in metrics.items():
                assert delta["delta"] == pytest.approx(
                    m[name][field] - m["fusion"][field]
                )
                assert delta["ci95"][0] <= delta["ci95"][1]
