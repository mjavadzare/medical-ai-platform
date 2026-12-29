import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_hierarchy as study


def test_hierarchy_report_and_prior_replay():
    root = study.training.OUTPUT
    report = study.oof.study.read(root / "comparison.json")
    with (root / "runs.csv").open(encoding="utf-8") as f:
        rows = [
            {k: v if k == "method" else float(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    assert len(rows) == 170 and report["replayed"] == 101
    assert report["means"] == study.base.summarize(rows)
    old = study.oof.study.read(study.data.OUTPUT / "comparison.json")
    assert report["validation"] == old["validation"]
    n = report["validation"]["patients"]
    for r in rows:
        name = r["method"]
        assert r["referrals"] == (0 if name.endswith(("_atto", "_dino")) else 20)
        if name.endswith(("_map", "_max")):
            assert r["inconsistent"] == 0
        if name.endswith("_fixed"):
            assert r["changed_referrals"] == 0
        assert r["boundary_disagreement"] <= r["inconsistent"]
        assert (
            r["both_wrong_boundary"]
            + r["boundary_disagreement"]
            - r["boundary_patient_correct"]
            == r["patient_misses"] + r["patient_overcalls"]
        )
        assert r["patient_cost"] == pytest.approx(
            r["patient_error"] + 4 * r["patient_misses"] / n
        )
    for method in ("confidence", "direct"):
        for k, v in old["means"]["route_" + method].items():
            if not k.startswith("dino_"):
                assert report["means"]["original_" + method][k] == v
    assert set(report["paired_direct_rates"]) == set(study.h.ARMS)
    for arm, metrics in report["paired_direct_rates"].items():
        for key, change in metrics.items():
            scale = (
                n
                if key
                in (
                    "boundary_disagreement",
                    "inconsistent",
                    "patient_misses",
                    "patient_overcalls",
                )
                else 1
            )
            new = np.array([r[key] for r in rows if r["method"] == arm + "_direct"])
            base = np.array([r[key] for r in rows if r["method"] == "original_direct"])
            np.testing.assert_allclose(
                (new - base) / scale, change["per_seed"], atol=1e-12
            )
            assert change["delta"] == pytest.approx(np.mean(change["per_seed"]))
            assert change["draws"] == 2000
