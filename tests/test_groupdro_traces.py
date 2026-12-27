"""Reconstruct each epoch's group mass from the committed training losses."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from modules.diabetic_retinopathy.training.frame_features import identity, partitions
from modules.diabetic_retinopathy.training.train_groupdro import (
    GROUPS,
    METHODS,
    OUTPUT,
    SEEDS,
    spec,
)


def test_all_training_traces():
    frames, digest = partitions()
    for name, (_, eta) in METHODS.items():
        report = json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))
        assert report["arm"] == name and report["config"] == spec(name)
        assert report["train_key"] == identity(
            frames["train"], "train", "original", digest
        )
        assert sum(report["train_counts"]) == report["n_train"] == len(frames["train"])
        assert report["n_val"] == len(frames["val"])
        df = pd.read_csv(OUTPUT / f"{name}.csv")
        assert set(df.seed) == set(SEEDS)
        for seed, run in zip(SEEDS, report["runs"], strict=True):
            assert run["seed"] == seed
            rows = df[df.seed == seed]
            assert list(rows.epoch) == list(range(1, report["config"]["epochs"] + 1))
            ce = rows[[f"ce_{g}" for g in GROUPS]].to_numpy()
            assert np.isfinite(ce).all() and (ce >= 0).all()
            actual = rows[[f"mass_{g}" for g in GROUPS]].to_numpy()
            expected = softmax(
                eta * np.vstack([np.zeros(len(GROUPS)), ce[:-1].cumsum(0)]), axis=1
            )
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(
                np.sum(run["validation"]["confusion"], axis=1),
                np.bincount(frames["val"].diagnosis),
            )
        for metric, mean in report["mean_validation"].items():
            assert mean == pytest.approx(
                np.mean([r["validation"][metric] for r in report["runs"]])
            )
