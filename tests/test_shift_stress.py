import csv
from collections import defaultdict

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import shift_stress as testbed


def test_resize_and_contrast_controls():
    x = np.zeros((224, 224, 3), np.uint8)
    x[20:112, 20:204] = 60
    x[112:204, 20:204] = 140
    original = x.copy()
    result = {k: testbed.transform(x, k) for k in testbed.VARIANTS}
    for image in result.values():
        assert image.shape == original.shape and image.dtype == np.uint8
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(result["original"], original)
    assert set(np.unique(result["contrast"])) == {0, 70, 130}
    assert np.count_nonzero(result["shrink"]) < np.count_nonzero(result["resample"])
    assert not result["shrink"][:18].any()
    np.testing.assert_array_equal(
        result["combined"], testbed.transform(result["contrast"], "shrink")
    )
    with pytest.raises(ValueError):
        testbed.transform(x, "bad")


def test_stress_outcomes_and_exact_baseline_replay():
    root = testbed.frames.OUTPUT
    read = testbed.study.oof.study.read
    report = read(root / "stress.json")
    original = read(root / "comparison.json")["cohorts"]
    audit = read(testbed.frames.deepdrid.OUTPUT / "audit.json")
    records = defaultdict(list)
    with (root / "stress.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row.pop("variant"), row.pop("field"))
            records[key].append(
                {k: v if k == "method" else float(v) for k, v in row.items()}
            )
    assert len(records) == 10
    assert report["size"] == testbed.SIZE and report["contrast"] == testbed.CONTRAST
    for name in testbed.study.data.ENCODERS:
        assert report["variants"]["original"]["hashes"][name] == audit["sha256"][name]
    for variant in testbed.VARIANTS:
        for field in ("field1", "field2"):
            means = report["variants"][variant][field]
            rows = records[variant, field]
            assert (
                len(rows) == 45
                and testbed.study.old.prior.base.summarize(rows) == means
            )
            if variant == "original":
                assert means == original[field]["means"]
            for r in rows:
                assert 0 <= r["zero_recall"] <= 1
                assert r["dino_patients"] == {"atto": 0, "dino": 100}.get(
                    r["method"], 20
                )
                assert r["patient_cost"] == pytest.approx(
                    r["patient_error"] + 0.04 * r["patient_misses"]
                )
