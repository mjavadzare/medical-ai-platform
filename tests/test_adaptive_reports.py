"""Verify aggregate release data without loading private image caches."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_adaptive as bench
from modules.diabetic_retinopathy.evaluation import tta_controls as controls


def test_rebuild_primary_and_check_rates():
    table = pd.read_csv(bench.OUTPUT / "summary.csv")
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    assert set(raw.seed) == set(ac.SEEDS)
    assert len(table) == 864
    assert set(table.model) == set(controls.MODELS)
    assert not table.duplicated(bench.KEYS).any()
    assert set(table.splits) == {30}
    assert set(table.images_per_split) == {115, 116, 150, 250}
    assert len(raw) == 4320
    pd.testing.assert_frame_equal(
        bench.summarize(raw),
        table[table.model == controls.PRIMARY].reset_index(drop=True),
        check_dtype=False,
        atol=1e-8,
    )
    rates = table.drop(
        columns=bench.KEYS
        + ["mean_size", "splits", "images_per_split", "fallback_splits"]
    )
    assert ((rates >= 0) & (rates <= 1) | rates.isna()).all().all()
    assert (table.error.isna() == (table.retention == 0)).all()


def test_matched_counts_and_grade_support():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    group = raw.groupby(["target", "sample", "seed"])
    assert group.size().eq(36).all()
    assert group.n.nunique().eq(1).all() and group.severe.nunique().eq(1).all()
    assert (raw.accepted <= raw.n).all()
    assert (raw.errors <= raw.accepted).all()
    assert (raw.misses <= raw.errors).all() and (raw.misses <= raw.severe).all()
    sets = raw.dropna(subset=["hits"])
    assert (sets[[f"hits{i}" for i in range(5)]].sum(axis=1) == sets.hits).all()
    assert (sets[[f"n{i}" for i in range(5)]].sum(axis=1) == sets.n).all()
    assert (sets.n3 + sets.n4 == sets.severe).all()
    assert (sets["size"] <= 5 * sets.n).all()
    assert (sets["size"] >= sets.n - sets.empty_count + 4 * sets.full).all()
    assert np.allclose(sets.worst30 * 30, np.round(sets.worst30 * 30))
    assert (
        raw[(raw.method == "confidence20") & (raw.labels <= 25) & (raw.labels > 0)]
        .fallback.eq(1)
        .all()
    )
