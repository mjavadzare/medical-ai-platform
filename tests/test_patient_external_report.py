import csv
from collections import defaultdict

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_patient_external as trial


def test_posthoc_confusion_matrices_recover_both_reports():
    root = trial.cohort.OUTPUT
    read = trial.oof.study.read
    matrices = read(root / "confusion.json")
    previous = read(trial.prior.study.OUTPUT / "comparison.json")
    cohorts = read(root / "comparison.json")["cohorts"]
    assert set(matrices) == {"deepdrid", "eyepacs", "eyepacs_strict"}
    for site, methods in matrices.items():
        reference = previous if site == "deepdrid" else cohorts[site]
        sample = reference["validation" if site == "deepdrid" else "sample"]
        assert methods.keys() == reference["means"].keys()
        for method, counts in methods.items():
            matrix = np.asarray(counts)
            assert matrix.shape == (5, 5) and (matrix >= 0).all()
            np.testing.assert_allclose(matrix.sum(1), sample["patient_grades"])
            row = reference["means"][method]
            assert row["patient_error"] == pytest.approx(
                1 - np.trace(matrix) / sample["patients"]
            )
            assert row["patient_misses"] == pytest.approx(matrix[3:, :3].sum())
            assert row["patient_overcalls"] == pytest.approx(matrix[:3, 3:].sum())


def test_external_report_consistency():
    root = trial.cohort.OUTPUT
    read = trial.oof.study.read
    audit = read(root / "audit.json")
    report = read(root / "comparison.json")
    assert report["lock"] == trial.frozen.LOCK and report["replayed"] == 45
    assert audit["key"] == trial.cohort.KEY
    assert set(audit["cohorts"]) == {"eyepacs", "mfiddr"}
    rows = defaultdict(list)
    with (root / "runs.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.pop("cohort")
            rows[name].append(
                {
                    k: v if k == "method" else float(v) if v else None
                    for k, v in row.items()
                }
            )
    assert rows.keys() == report["cohorts"].keys()
    expected = {"eyepacs", "mfiddr"}
    primary = audit["cohorts"]["eyepacs"]
    if primary["primary"]["patients"] != primary["strict"]["patients"]:
        expected.add("eyepacs_strict")
    assert set(rows) == expected
    for site, block in rows.items():
        source = site.removesuffix("_strict")
        meta = audit["cohorts"][source]
        assert meta["source_sha256"] == report["sources"][source]
        assert meta["before"]["patients"] == {"eyepacs": 2500, "mfiddr": 12}[source]
        assert (
            meta["overlap"]["within"]["images"]
            == meta["before"]["patients"] * trial.cohort.FIELDS[source] * 2
        )
        result = report["cohorts"][site]
        assert (
            result["sample"]
            == meta["strict" if site.endswith("_strict") else "primary"]
        )
        assert len(block) == 45 and trial.prior.base.summarize(block) == result["means"]
        n = result["sample"]["patients"]
        severe = sum(result["sample"]["patient_grades"][3:])
        assert result["budget"] == n - n * 4 // 5
        ix = {(r["method"], r["seed"]): r for r in block}
        for row in block:
            seed = row["seed"]
            assert row["dino_patients"] == {"atto": 0, "dino": n}.get(
                row["method"], result["budget"]
            )
            assert (
                row["patient_misses"] <= severe
                and row["patient_overcalls"] <= n - severe
            )
            assert (
                row["patient_misses"]
                == ix["atto", seed]["patient_misses"]
                - row["repaired_misses"]
                + row["introduced_misses"]
            )
            assert row["patient_cost"] == pytest.approx(
                row["patient_error"] + 4 * row["patient_misses"] / n
            )
            assert row["patient_cost"] == pytest.approx(
                ix["direct", seed]["patient_cost"]
                + (row["gain_removed"] - row["gain_added"]) / n
            )
        if source == "mfiddr":
            assert "paired_patient_minus" not in result
            continue
        comparisons = result["paired_patient_minus"]
        assert set(comparisons) == (
            {"direct"}
            if site.endswith("_strict")
            else {"direct", "confidence", "full", "eyes"}
        )
        for control, metrics in comparisons.items():
            for key, change in metrics.items():
                divisor = (
                    n
                    if key
                    in (
                        "patient_misses",
                        "patient_overcalls",
                        "boundary_disagreement",
                        "inconsistent",
                    )
                    else 1
                )
                delta = [
                    (ix["patient", s][key] - ix[control, s][key]) / divisor
                    for s in trial.prior.mv.SEEDS
                ]
                np.testing.assert_allclose(delta, change["per_seed"], atol=1e-12)
                assert change["delta"] == pytest.approx(np.mean(delta))
                assert (
                    change["draws"] == 2000 and change["ci95"][0] <= change["ci95"][1]
                )
