import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import external_validation as ev


def test_paired_draws_match_direct_scores():
    y = np.tile(np.arange(5), 12)
    parts = np.repeat(["a", "b"], 30)
    rng = np.random.default_rng(12)
    p = rng.random((len(y), 5))
    p[:8] = 1
    p /= p.sum(1, keepdims=True)
    thresholds = {"2": 0.6, "3": 0.4}
    idx = ev.stratified(y, parts, draws=6)
    np.testing.assert_array_equal(idx, ev.stratified(y, parts, draws=6))
    draws = ev.bootstrap(y, p, thresholds, idx)
    for i, ix in enumerate(idx):
        for part in ("a", "b"):
            np.testing.assert_array_equal(
                np.bincount(y[ix][parts[ix] == part]), [6] * 5
            )
        direct = {
            **ev.classification(y[ix], p[ix], torch.full((len(y),), 180)),
            **ev.decisions(y[ix], p[ix], thresholds),
        }
        assert set(draws) == set(direct)
        for k, v in direct.items():
            assert draws[k][i] == pytest.approx(v)


def test_cutoff_replay_rejects_changed_seed_or_distribution():
    y = np.arange(5)
    p = np.eye(5)
    record = {"readout": "r", "runs": [{"seed": 10, "cutoffs": {"2": 0.0, "3": 0.0}}]}
    assert ev.verify_cutoffs(record, "r", 10, y, p) == {"2": 0.0, "3": 0.0}
    for readout, probs in [("other", p), ("r", p[::-1])]:
        with pytest.raises(ValueError, match="mismatch"):
            ev.verify_cutoffs(record, readout, 10, y, probs)
    record["runs"][0]["seed"] = 50
    with pytest.raises(ValueError, match="mismatch"):
        ev.verify_cutoffs(record, "r", 10, y, p)


def test_strata_must_be_present():
    with pytest.raises(ValueError, match="stratum"):
        ev.stratified(np.array([0, 1, 3]), np.array(["a"] * 3))


def test_grade_confusion_uses_argmax_and_keeps_absent_classes():
    p = np.array([[0.1, 0, 0.4, 0.2, 0.3], [0.1, 0.1, 0, 0, 0.8]])
    matrix = np.array(ev.grade_matrix(np.array([3, 4]), p))
    assert matrix.shape == (5, 5)
    assert matrix[3, 2] == matrix[4, 4] == 1


def test_geometric_screen_flags_both_copies_only_in_sensitivity_subset():
    rng = np.random.default_rng(14)
    a = rng.integers(50, 255, (224, 224, 3), dtype=np.uint8)
    images = np.stack([a, a, np.zeros_like(a)])
    keep, report = ev.screen(images)
    assert keep.tolist() == [False, False, True]
    assert report["pairs_ge10"] == 1
