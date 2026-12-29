import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_oof as trial


def test_paired_resamples_keep_duplicates_and_rerank():
    scores = np.tile(np.arange(10), (5, 1))
    errors = scores >= 6
    new, old = (scores, errors), (-scores, errors)
    result = trial.paired(new, old, draws=201)
    assert result["delta"] == -0.25 and result["improved"] == 5
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(201):
        indices = rng.integers(10, size=10)
        ordered = np.sort(indices)
        differences.append((ordered[:8] >= 6).mean() - (ordered[-8:] >= 6).mean())
    np.testing.assert_allclose(result["ci95"], np.quantile(differences, [0.025, 0.975]))
    assert trial.paired(new, new, draws=10)["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        trial.paired((scores[:4], errors[:4]), (scores[:4], errors[:4]))


def test_paired_preserves_seed_order_and_stable_ties():
    scores = np.ones((5, 5))
    errors = np.eye(5, dtype=bool)
    result = trial.paired((scores, errors), (scores, ~errors), draws=10)
    assert result["per_seed"] == [-0.5] * 4 + [-1.0]


def test_replay_fails_on_changed_or_missing_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(trial.bench, "OUTPUT", tmp_path)
    (tmp_path / "grading.csv").write_text("method,seed,site,aurc\nsoft,10,ddr,0.5\n")
    (tmp_path / "matched80.csv").write_text("method,seed,site,errors\nsoft,10,ddr,7\n")
    row = {
        "method": "soft",
        "seed": 10,
        "site": "ddr",
        "aurc": 0.5,
        "matched_errors": 7,
    }
    trial.check_history([row], {})
    for rows in ([], [row, row], [dict(row, matched_errors=8)], [dict(row, aurc=0.6)]):
        with pytest.raises(ValueError):
            trial.check_history(rows, {})


def test_published_design_and_paired_results():
    root = trial.oof.OUTPUT
    folds = trial.study.read(root / "folds.json")
    result = trial.study.read(root / "comparison.json")
    assert result["targets"] == folds["held_logits"]
    assert result["audit"]["split"] == folds["audit"]["split"]
    counts = np.array(folds["audit"]["held_counts"])
    assert counts.shape == (5, 2, 5)
    assert counts.sum(axis=(0, 2)).tolist() == [2229, 405]
    with (root / "runs.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 183
    for site, n in (("messidor2", 172), ("ddr", 172), ("aptos", 224)):
        errors = {}
        for method, sites in result["means"].items():
            block = [r for r in rows if r["method"] == method and r["site"] == site]
            expected = (
                [""] if method == "teacher" else list(map(str, trial.distill.SEEDS))
            )
            assert [r["seed"] for r in block] == expected
            assert all(int(r["matched_retained"]) == n for r in block)
            errors[method] = np.array([float(r["matched_errors"]) for r in block]) / n
            for field, value in sites[site].items():
                assert np.mean([float(r[field]) for r in block]) == pytest.approx(value)
            if method.endswith("_confidence"):
                auxiliary = result["means"][method.removesuffix("_confidence")][site]
                for metric in ("macro_f1", "qwk", "brier"):
                    assert auxiliary[metric] == sites[site][metric]
        for comparison, change in result["matched_error_changes"][site].items():
            new, old = comparison.split("_minus_")
            delta = errors[new] - errors[old]
            np.testing.assert_allclose(delta, change["per_seed"])
            assert delta.mean() == pytest.approx(change["delta"])
            assert change["draws"] == 2000
