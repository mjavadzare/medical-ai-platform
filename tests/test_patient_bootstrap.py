import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import patient_bootstrap as boot
from modules.diabetic_retinopathy.evaluation.matched_referral import accept


def test_patient_resamples_match_explicit_policy_replacement():
    patients = np.tile([7, 3, 5], 4)
    rng = np.random.default_rng(1)
    scores = {
        name: rng.integers(4, size=(5, 12))
        for name in ("soft", "gain_5", "direct_cost")
    }
    student, teacher = rng.choice([0, 1, 5], size=(2, 5, 12))
    result = boot.compare(patients, scores, student - teacher, draws=107)

    def policy(name, ix):
        keep = np.stack([accept(row[ix]) for row in scores[name]])
        return np.where(keep, student[:, ix], teacher[:, ix]).mean(1)

    sample = np.random.default_rng(42).choice([3, 5, 7], size=(107, 3))
    indices = [
        np.sort(np.concatenate([np.where(patients == pid)[0] for pid in draw]))
        for draw in sample
    ]
    for a, b in boot.PAIRS:
        row = result[a + "_minus_" + b]
        delta = policy(a, np.arange(12)) - policy(b, np.arange(12))
        np.testing.assert_allclose(row["per_seed"], delta, atol=1e-12)
        draws = [(policy(a, ix) - policy(b, ix)).mean() for ix in indices]
        np.testing.assert_allclose(
            row["ci95"], np.quantile(draws, [0.025, 0.975]), atol=1e-12
        )
    with pytest.raises(ValueError):
        boot.clusters(patients[:-1])
    with pytest.raises(ValueError):
        boot.compare(patients, scores, student[:4])
