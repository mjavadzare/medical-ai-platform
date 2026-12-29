import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import validate_independent as check


def test_patient_undercalls_include_mistakes_after_handoff():
    pid = np.repeat([1, 2, 3], 4)
    grades = np.array([4, 4, 3, 3, 4, 4, 0, 0, 0, 0, 1, 1])
    student = grades.copy()
    student[:4] = 0
    teacher = grades.copy()
    teacher[4:6] = 1
    keep = np.ones(12, bool)
    keep[4:6] = False
    row = check.metrics(grades, pid, student, teacher, keep)
    assert row["system_misses"] == 6
    assert row["affected_patients"] == 2
    assert row["cost_5"] == 2.5
    assert row["system_error"] == 0.5
    assert check.metrics(grades, pid, student, teacher, ~keep)["affected_patients"] == 0


def test_only_soft_student_supplies_router_features(monkeypatch):
    seen = []

    def score(p, model):
        seen.append(p)
        return {"gain_5": np.zeros(len(p))}

    monkeypatch.setattr(check.defer, "scores", score)
    p = {"cal": np.ones((7, 5)), "external": np.ones((12, 5))}
    s = {k: np.zeros(len(a)) for k, a in p.items()}
    models = {"10": {"models": {}}}
    assert len(list(check.policies("hard", 10, p, s, models))) == 1
    assert not seen
    policies = list(check.policies("soft", 10, p, s, models))
    assert len(policies) == 2
    assert seen[0] is p["cal"] and seen[1] is p["external"]
    with pytest.raises(KeyError):
        list(check.policies("soft", 20, p, s, models))


def test_published_holdout_and_intervals():
    root = check.deepdrid.OUTPUT
    audit = check.study.read(root / "audit.json")
    report = check.study.read(root / "comparison.json")
    assert report["audit"] == audit and report["historical_rows"] == 588
    assert audit["primary"] == audit["all"]
    assert audit["primary"]["patients"] == 100
    assert not any(row["exact_pairs"] for row in audit["matches"].values())
    with (root / "runs.csv").open(encoding="utf-8") as f:
        rows = [
            {
                k: v if k in ("method", "policy", "site") else (float(v) if v else None)
                for k, v in raw.items()
            }
            for raw in csv.DictReader(f)
        ]
    assert len(rows) == 392
    assert check.trial.summarize(rows) == report["means"]
    for r in rows:
        info = audit[r["site"]]
        n = info["images"]
        assert n == 4 * info["patients"]
        assert r["system_error"] == r["system_errors"] / n
        assert r["cost_5"] == (r["system_errors"] + 4 * r["system_misses"]) / n
        assert (
            r["system_misses"]
            <= 4 * r["affected_patients"]
            <= 4 * info["severe_patients"]
        )
        if r["policy"] == "matched":
            assert r["retained"] == n * 4 // 5
    for site, changes in report["paired"].items():
        matched = {
            name: np.array(
                [
                    r["cost_5"]
                    for r in rows
                    if r["method"] == name
                    and r["site"] == site
                    and r["policy"] == "matched"
                ]
            )
            for name in ("soft", "gain_5", "direct_cost")
        }
        for a, b in check.patient_bootstrap.PAIRS:
            pair = changes[a + "_minus_" + b]
            assert pair["patients"] == audit[site]["patients"] and pair["draws"] == 2000
            np.testing.assert_allclose(
                matched[a] - matched[b], pair["per_seed"], atol=1e-12
            )
            assert pair["delta"] == pytest.approx(np.mean(pair["per_seed"]))
