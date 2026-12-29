import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import robust_metrics as study
from modules.diabetic_retinopathy.evaluation.matched_referral import accept


def test_bootstrap_matches_manual_reranking_and_correct_denominators():
    rng = np.random.default_rng(2026)
    y = np.arange(13) % 5

    def sample():
        a, b = rng.integers(0, 5, (2, len(y)))
        eyes = np.column_stack([y, y])
        return (
            rng.integers(0, 3, len(y)),
            study.hm.losses(eyes, eyes, a),
            study.hm.losses(eyes, eyes, b),
        )

    trials = {key: [sample() for _ in range(5)] for key in ("new", "base")}

    def replay(key, ix):
        block = []
        for score, a, b in trials[key]:
            mask = accept(score[ix])
            losses = np.where(mask[:, None], a[ix], b[ix])
            grade = y[ix]
            block.append(
                [
                    1 - losses[grade == 0, 7].mean(),
                    losses[:, 7].mean(),
                    losses[:, 6].mean(),
                    losses[grade >= 3, 4].mean(),
                    losses[grade < 3, 5].mean(),
                ]
            )
        return np.array(block)

    expected = replay("new", np.arange(len(y))) - replay("base", np.arange(len(y)))
    ids = study.shift.strata(y, np.random.default_rng(42), 27)
    boot = np.array([(replay("new", ix) - replay("base", ix)).mean(0) for ix in ids])
    actual = study.paired(trials, y, "new", draws=27)["base"]
    for i, key in enumerate(study.KEYS):
        np.testing.assert_allclose(actual[key]["per_seed"], expected[:, i], atol=1e-12)
        np.testing.assert_allclose(
            actual[key]["ci95"], np.quantile(boot[:, i], [0.025, 0.975]), atol=1e-12
        )
    with pytest.raises(ValueError):
        study.paired(trials, y, "absent")
