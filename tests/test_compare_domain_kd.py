import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_domain_kd as comp


def test_transfer_conditioning_and_uncertainty():
    y = np.array([0, 0, 1, 2])
    q = np.eye(5)[[0, 0, 0, 2]]
    p = np.eye(5)[[0, 1, 1, 2]]
    m = comp.transfer(p, q, y)
    assert m["uncertainty_gap"] == 0
    assert m["agreement"] == 0.5
    assert m["brier"] == 0.5
    assert comp.summarize_transfer([m])["zero_retention"] == 0.5
    no_zero = comp.transfer(q, p, np.ones_like(y))
    assert comp.summarize_transfer([no_zero])["zero_retention"] is None


def test_standalone_bootstrap_uses_only_atto_and_matches_explicit_resampling():
    y = np.array([0, 0, 1, 1, 2, 2, 3])
    rng = np.random.default_rng(101)

    def sample():
        a = rng.integers(0, 5, len(y))
        eyes = np.stack([y, y], 1)
        losses = comp.robust_metrics.hm.losses(eyes, eyes, a)
        return a, (rng.random(len(y)), losses, np.ones_like(losses))

    trials = {}
    predictions = {}
    for name in ("combined", "specific"):
        pred, rows = zip(*(sample() for _ in range(5)), strict=True)
        trials[name] = rows
        predictions[name] = np.stack(pred)

    def cost(pred, idx):
        actual = y[idx]
        return (
            (actual != pred[:, idx]) + 4 * ((actual >= 3) & (pred[:, idx] < 3))
        ).mean(1)

    rng = np.random.default_rng(42)
    draws = np.concatenate(
        [
            comp.robust_metrics.shift.strata(y, rng, count, observed_only=True)
            for count in (32, 32, 11)
        ]
    )

    def delta(idx):
        return cost(predictions["combined"], idx) - cost(predictions["specific"], idx)

    observed = comp.standalone(trials, y, 75)["patient_cost"]
    assert observed["per_seed"] == pytest.approx(delta(np.arange(len(y))))
    expected = np.quantile([delta(idx).mean() for idx in draws], [0.025, 0.975])
    assert observed["ci95"] == pytest.approx(expected)
