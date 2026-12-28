"""Independently cross-check both target reports without local research data."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_multisource import (
    PAIRS,
    PRIMARY,
    internal,
)
from modules.diabetic_retinopathy.evaluation.external_controls import reference
from modules.diabetic_retinopathy.evaluation.external_validation import load_locks
from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.multisource_data import OUTPUT


def test_source_and_transfer_results():
    result = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    digest = result["split_sha256"]
    source = multi.read_source(digest)
    assert source["counts"] == {
        "aptos": [1149, 214, 589, 107, 170],
        "idrid": [133, 18, 133, 73, 48],
    }
    for model in source["methods"].values():
        for run in model["runs"]:
            for k in (2, 3):
                assert run["operating"][f"specificity{k}"] >= 0.95
                assert 0 <= run["cutoffs"][str(k)] <= 1
    study = reference(digest)
    aptos = internal(study, load_locks(study), source, dg.read_source(digest))
    with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    table = {r["method"]: r for r in rows}
    assert len(table) == len(rows) == 83 and set(table) == set(aptos)
    assert result["draws"] == 1000 and result["primary"] == list(PRIMARY)
    assert result["seeds"] == list(multi.SEEDS)
    for target, n in (("messidor2", 350), ("ddr", 250)):
        entry = result["targets"][target]
        audit = json.loads(
            (OUTPUT / f"{target}_audit.json").read_text(encoding="utf-8")
        )
        assert audit == entry["audit"] and sum(audit["clean_grades"]) == n
        assert audit["exact_source_rows"] == audit["exact_target_groups"] == 0
        methods = entry["methods"]
        assert set(methods) == set(aptos)
        for name, row in methods.items():
            assert float(table[name]["aptos_f1"]) == pytest.approx(aptos[name])
            assert [r["seed"] for r in row["runs"]] == list(multi.SEEDS)
            for run in row["runs"]:
                cm = np.array(run["confusion"])
                np.testing.assert_array_equal(cm.sum(1), audit["clean_grades"])
                assert run["macro_f1"] == pytest.approx(
                    (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
                )
                assert run["mae"] == pytest.approx(
                    (cm * np.abs(np.subtract.outer(np.arange(5), np.arange(5)))).sum()
                    / n
                )
            for k, v in row["mean"].items():
                assert v == pytest.approx(np.mean([r[k] for r in row["runs"]]))
                assert float(table[name][f"{target}_{k}"]) == pytest.approx(v)
        assert [(c["candidate"], c["reference"]) for c in entry["contrasts"]] == PAIRS
        for c in entry["contrasts"]:
            a, b = [methods[c[k]]["mean"] for k in ("candidate", "reference")]
            assert set(c["interval_95"]) == set(c["delta"]) == set(a) - {"unflagged_f1"}
            for metric, (lo, hi) in c["interval_95"].items():
                assert np.isfinite([lo, hi]).all() and lo <= hi
                assert c["delta"][metric] == pytest.approx(a[metric] - b[metric])
