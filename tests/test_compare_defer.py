import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_defer as trial


def test_teacher_can_both_fix_and_introduce_severe_errors():
    y = np.array([4, 3, 0, 2, 4])
    pred = np.array([0, 3, 1, 2, 1])
    expert = np.array([4, 1, 0, 3, 4])
    result = trial.metrics(y, pred, expert, np.array([False] * 4 + [True]))
    assert result["fixed"] == result["introduced"] == 2
    assert result["misses_fixed"] == result["misses_introduced"] == 1
    assert result["accepted_errors"] == result["accepted_misses"] == 1
    assert result["system_errors"] == 3 and result["system_misses"] == 2
    assert result["cost_5"] == 11 / 5
    assert result["cost_10"] == 21 / 5
    with pytest.raises(ValueError):
        trial.metrics(y, pred, expert, np.ones(5))


def test_reranked_bootstrap_matches_explicit_delegation():
    rng = np.random.default_rng(20)
    s, b = rng.random((2, 5, 11))
    student, teacher = rng.choice([0, 1, 5], size=(2, 5, 11))
    s[:, 0] = s[:, 1]

    def delta(ix):
        def system(score):
            keep = np.stack([trial.matched.accept(row[ix]) for row in score])
            return np.where(keep, student[:, ix], teacher[:, ix]).mean(1)

        return system(s) - system(b)

    result = trial.paired(s, b, student - teacher, draws=109)
    np.testing.assert_allclose(result["per_seed"], delta(np.arange(11)), atol=1e-12)
    samples = np.random.default_rng(42).integers(11, size=(109, 11))
    boot = [delta(ix).mean() for ix in samples]
    np.testing.assert_allclose(
        result["ci95"], np.quantile(boot, [0.025, 0.975]), atol=1e-12
    )
    with pytest.raises(ValueError):
        trial.paired(s, b[:3], student - teacher)
    assert trial.paired(s, s, student - teacher, draws=10)["ci95"] == [0, 0]


def test_published_routing_counts_and_costs():
    root = trial.folds.OUTPUT
    report = trial.study.read(root / "comparison.json")
    assert (
        report["students"]
        == trial.study.read(root / "routers.json")["folds"]["students"]
    )
    assert (
        report["cohort"]
        == trial.study.read(trial.oof.OUTPUT / "comparison.json")["audit"]
    )
    rows = []
    with (root / "runs.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                k: float(v) if k.startswith("cost_") else int(v or 0)
                for k, v in r.items()
                if k not in ("policy", "site", "method")
            }
            row.update({k: r[k] for k in ("policy", "site", "method")})
            row["seed"] = row["seed"] or None
            rows.append(row)
    assert len(rows) == 588
    assert trial.summarize(rows) == report["means"]
    base = {(r["site"], r["seed"]): r for r in rows if r["method"] == "soft_only"}
    for r in rows:
        n = report["cohort"]["n"][r["site"]]
        if r["policy"] == "matched":
            assert r["retained"] == n * 4 // 5
        for w in (2, 5, 10):
            assert (
                r[f"cost_{w}"]
                == (r["system_errors"] + (w - 1) * r["system_misses"]) / n
            )
        assert r["accepted_misses"] <= r["accepted_errors"] <= r["retained"]
        if r["method"] in ("soft", "student_cost", "gain_5", "direct_cost"):
            before = base[r["site"], r["seed"]]
            assert (
                r["system_errors"]
                == before["system_errors"] + r["introduced"] - r["fixed"]
            )
            assert (
                r["system_misses"]
                == before["system_misses"] + r["misses_introduced"] - r["misses_fixed"]
            )
    for site, change in report["gain_5_minus_soft"].items():
        methods = report["means"]["matched"][site]
        assert change["delta"] == pytest.approx(
            methods["gain_5"]["cost_5"] - methods["soft"]["cost_5"]
        )
        assert change["draws"] == 2000
