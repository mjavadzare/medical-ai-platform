import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_disagreement as trial


def test_disagreement_report():
    root = trial.study.OUTPUT
    read = trial.oof.study.read
    report = read(root / "comparison.json")
    routers = read(root / "routers.json")
    assert routers["crossfit"] == read(root / "crossfit.json")
    key = routers["crossfit"]["key"]
    assert key["audit"]["key"]["validation"] == report["validation"]
    assert [fold["patients"] for fold in key["held_out"]] == [40] * 5
    assert set(routers["runs"]) == {str(s) for s in trial.mv.SEEDS}
    for run in routers["runs"].values():
        assert set(run["models"]) == set(trial.dr.ARMS)
    with (root / "runs.csv").open(encoding="utf-8") as f:
        rows = [
            {k: v if k == "method" else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    assert len(rows) == 45
    assert trial.replay(rows) == report["replayed"] == 20
    assert trial.base.summarize(rows) == report["means"]
    lookup = {(r["seed"], r["method"]): r for r in rows}
    for r in rows:
        direct = lookup[r["seed"], "direct"]
        atto = lookup[r["seed"], "atto"]
        assert r["dino_patients"] == {"atto": 0, "dino": 100}.get(r["method"], 20)
        assert (
            r["patient_misses"]
            == atto["patient_misses"] - r["repaired_misses"] + r["introduced_misses"]
        )
        assert r["patient_cost"] == pytest.approx(
            r["patient_error"] + 0.04 * r["patient_misses"]
        )
        assert r["patient_cost"] == pytest.approx(
            direct["patient_cost"] + (r["gain_removed"] - r["gain_added"]) / 100
        )
        if r["method"] == "boundary_first":
            assert r["sent_conflicts"] == min(atto["boundary_disagreement"], 20)

    paired = report["paired_full_minus_reference"]
    for candidate, reference, result in (
        ("full", "direct", paired["direct"]),
        ("full", "eyes", paired["eyes"]),
        ("patient", "direct", report["posthoc_patient_minus_direct"]),
    ):
        for metric in trial.hm.OUTCOMES:
            scale = (
                100
                if metric
                in (
                    "boundary_disagreement",
                    "inconsistent",
                    "patient_misses",
                    "patient_overcalls",
                )
                else 1
            )
            delta = [
                (lookup[s, candidate][metric] - lookup[s, reference][metric]) / scale
                for s in trial.mv.SEEDS
            ]
            stats = result[metric]
            np.testing.assert_allclose(stats["per_seed"], delta, atol=1e-12)
            assert stats["delta"] == pytest.approx(np.mean(delta))
            assert stats["draws"] == 2000 and stats["ci95"][0] <= stats["ci95"][1]
