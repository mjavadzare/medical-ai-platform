from collections import defaultdict

import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_patient_external as trial


def test_single_grade_cohort_does_not_impute_missing_metrics():
    y = np.zeros((5, 2), dtype=int)
    row = trial.prior.hm.measure(y, y, y[:, 0])
    block = [dict(row, method="patient", seed=s) for s in trial.prior.mv.SEEDS]
    stats = trial.prior.base.summarize(block)["patient"]
    for k in ("discordant_mae", "eye_qwk", "patient_qwk"):
        assert stats[k] is None
    assert stats["patient_mae"] == 0


@pytest.mark.parametrize("fields", [1, 2])
def test_patient_subset_retains_all_views(fields):
    x = torch.arange(6 * fields * 4).reshape(-1, 4)
    entry = {name: x for name in trial.data.ENCODERS}
    entry["grades"] = torch.arange(6).reshape(3, 2)
    mask = torch.tensor([True, False, True])
    raw, y = trial.subset(entry, fields, mask)
    assert y.tolist() == [[0, 1], [4, 5]]
    for features in raw.values():
        assert torch.equal(features, torch.cat([x[: 2 * fields], x[-2 * fields :]]))


def test_paired_comparison_scales_counts_to_actual_cohort():
    # Twelve patients give three slots and stable ties select the final three.
    n = 12
    samples = defaultdict(list)
    rng = np.random.default_rng(42)
    y = np.column_stack([np.arange(n) % 5, np.zeros(n, dtype=int)])
    rows = []
    for seed in trial.prior.mv.SEEDS:

        def pair():
            return rng.dirichlet(np.ones(5), (n, 2)), rng.dirichlet(np.ones(5), n)

        a, b = pair(), pair()
        models = {
            name: {"weights": [0.0] * x.shape[1], "bias": 0.0}
            for name, x in trial.prior.dr.features(*a).items()
        }
        rows.extend(trial.prior.evaluate_seed(y, a, b, models, seed, samples))
    means = trial.prior.base.summarize(rows)
    assert means["patient"]["dino_patients"] == 3
    result = trial.prior.compare(samples, means, "patient", ("direct",))["direct"]
    delta = means["patient"]["patient_misses"] - means["direct"]["patient_misses"]
    assert result["patient_misses"]["delta"] * n == pytest.approx(delta)
    assert result["patient_cost"]["delta"] == pytest.approx(
        means["patient"]["patient_cost"] - means["direct"]["patient_cost"]
    )
