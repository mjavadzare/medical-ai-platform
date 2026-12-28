import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation.compare_domain_generalization import (
    CONTRASTS,
    PRIMARY,
    check_replay,
    contrasts,
    evaluate_run,
    verify_run,
)
from modules.diabetic_retinopathy.evaluation.external_controls import cutoff, decisions


def test_frozen_cutoffs_and_clean_cohort():
    y = np.tile(np.arange(5), 2)
    p = np.eye(5)[y]
    p[5:] = 0.25 * (1 - p[5:])
    keep = np.arange(10) < 5
    cuts = {str(k): cutoff(y[keep], p[keep], k) for k in (2, 3)}
    run = {"seed": 10, "cutoffs": cuts, "operating": decisions(y[keep], p[keep], cuts)}
    assert verify_run(run, 10, y[keep], p[keep]) == cuts
    metrics, sub, matrix = evaluate_run(
        y, p, keep, torch.full((5,), 180), {"other": ~keep}, cuts
    )
    assert metrics["macro_f1"] == 1 and sub["other"] == 0
    np.testing.assert_array_equal(matrix, np.eye(5))
    with pytest.raises(ValueError, match="operating"):
        verify_run(run, 10, y, p)
    with pytest.raises(ValueError, match="control"):
        check_replay({"runs": [run]}, {"runs": []})


def test_contrasts_subtract_paired_draws_before_intervals():
    assert (PRIMARY, "resnet50_identity_dro_plain_05") in CONTRASTS
    draws, results = {}, {}
    for pair in CONTRASTS:
        for arm in pair:
            delta = float(arm == PRIMARY) * 0.125
            draws[arm] = {"macro_f1": np.array([0.25, 0.5, 0.75]) + delta}
            results[arm] = {"mean": {"macro_f1": 0.5 + delta}}
    rows = contrasts(draws, results)
    assert len(rows) == 6
    for row in rows:
        value = 0.125 if row["candidate"] == PRIMARY else 0.0
        assert row["delta"]["macro_f1"] == value
        assert row["interval_95"]["macro_f1"] == [value, value]
