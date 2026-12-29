import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_multiview as trial


def test_published_patient_costs_and_paired_mae():
    root = trial.data.OUTPUT
    report = trial.study.read(root / "comparison.json")
    with (root / "runs.csv").open(encoding="utf-8") as f:
        rows = [
            {k: v if k == "method" else float(v) if v else None for k, v in r.items()}
            for r in csv.DictReader(f)
        ]
    assert len(rows) == 101
    assert (
        report["validation"]
        == trial.study.read(root / "audit.json")["key"]["validation"]
    )
    assert report["means"] == trial.summarize(rows)
    for row in rows:
        if row["method"].startswith("route_"):
            assert row["dino_views"] == 80 and row["dino_patients"] == 20
        if row["method"] in ("prior_soft", "prior_direct_cost", "prior_gain_5"):
            assert row["dino_views"] == 80
        for unit, n in (("eye", 200), ("patient", 100)):
            assert row[unit + "_cost"] == pytest.approx(
                row[unit + "_error"] + 4 * row[unit + "_misses"] / n
            )
        assert row["boundary_disagreement"] <= row["inconsistent"]
    for pair, change in report["paired"].items():
        a, b = pair.split("_minus_")
        for k, d in change.items():
            new = np.array([r[k] for r in rows if r["method"] == a])
            old = np.array([r[k] for r in rows if r["method"] == b])
            np.testing.assert_allclose(new - old, d["per_seed"], atol=1e-12)
            assert d["delta"] == pytest.approx((new - old).mean())
            assert d["draws"] == 2000
