"""Cross-check the published results independently of the local image files."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.external_controls import (
    COMPARATORS,
    OUTPUT,
    SEEDS,
    SELECTED,
    reference,
)
from modules.diabetic_retinopathy.evaluation.external_validation import load_locks


def test_summary_matches_both_benchmarks():
    source = OUTPUT.parents[1] / "shortcut_mitigation/foundation/comparison.json"
    internal = json.loads(source.read_text(encoding="utf-8"))
    external = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(internal["methods"]) == 86
    assert {row["method"] for row in rows} == set(internal["methods"])
    for row in rows:
        key = row["method"]
        means = external["methods"][key]["means"]
        f1 = internal["methods"][key]["mean"]["macro_f1"]
        assert row["internal_reference"] == str(key == SELECTED)
        assert row["prespecified_comparator"] == str(key in COMPARATORS)
        assert float(row["aptos_macro_f1"]) == pytest.approx(f1)
        assert float(row["idrid_minus_aptos_macro_f1"]) == pytest.approx(
            means["clean"]["macro_f1"] - f1
        )
        for metric, value in means["clean"].items():
            assert float(row[f"idrid_{metric}"]) == pytest.approx(value)
        for subset in set(means) - {"clean"}:
            assert float(row[f"idrid_{subset}_macro_f1"]) == pytest.approx(
                means[subset]["macro_f1"]
            )


def test_external_artifacts_match_inputs():
    d = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    audit = json.loads((OUTPUT / "audit.json").read_text(encoding="utf-8"))
    assert d["cohort"] == audit
    assert audit["exact_cross"] == 0 and audit["exact_within_clean"] == 0
    assert (
        audit["n"] - sum(g["excluded"] for g in audit["duplicate_groups"])
        == audit["clean_n"]
        == 507
    )
    assert d["geometric_review"]["candidate_pairs"] == audit["phash_within_clean"]
    assert d["selection"] == SELECTED and d["seeds"] == list(SEEDS)
    controls = load_locks(reference(d["aptos_split_sha256"]))
    assert set(controls) == set(d["methods"])
    expected = {"clean", "all", "source_train", "source_test"}
    if d["geometric_review"]["rows_in_pairs_ge10"]:
        expected.add("geometric_sensitivity")
    for name, row in d["methods"].items():
        assert set(row["means"]) == expected
        for k, v in row["means"]["clean"].items():
            assert v == pytest.approx(np.mean([r[k] for r in row["runs"]]))
        for run, locked, seed in zip(
            row["runs"], controls[name]["runs"], SEEDS, strict=True
        ):
            assert run["seed"] == seed == locked["seed"]
            for k in (2, 3):
                assert locked[f"specificity{k}"] >= 0.95
                assert 0 <= locked["cutoffs"][str(k)] <= 1
            matrix = np.asarray(run["confusion"])
            np.testing.assert_array_equal(matrix.sum(1), audit["clean_grades"])
            f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
            assert f1.mean() == pytest.approx(run["macro_f1"])
            assert matrix[3:, :2].sum() == run["miss3_to_lt2"]
            assert matrix[3:, :3].sum() == run["miss3"]
            assert run["mae"] == pytest.approx(
                (matrix * np.abs(np.arange(5)[:, None] - np.arange(5))).sum() / 507
            )
    assert set(d["paired_delta_95"]) == set(COMPARATORS)
    for contrasts in d["paired_delta_95"].values():
        assert set(contrasts) == set(d["methods"][SELECTED]["means"]["clean"])
        assert all(
            np.isfinite([lo, hi]).all() and lo <= hi for lo, hi in contrasts.values()
        )
