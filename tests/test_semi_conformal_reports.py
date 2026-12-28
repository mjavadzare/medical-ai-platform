"""Check the committed release data without model checkpoints or patient images."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import compare_semi_conformal as bench


def test_rebuild_semisupervised_summary_and_contrasts():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    summary = pd.read_csv(bench.OUTPUT / "summary.csv")
    paired = pd.read_csv(bench.OUTPUT / "paired.csv")
    assert (len(raw), len(summary), len(paired)) == (6960, 1392, 456)
    assert set(summary.model) == set(bench.controls.MODELS)
    assert not summary.duplicated(bench.KEYS).any()
    assert summary.splits.eq(30).all()
    assert (summary.mean_abs_gap + 1e-9 >= summary.shortfall).all()
    np.testing.assert_allclose(
        summary.mean_abs_gap, summary.coverage - 0.9 + 2 * summary.shortfall, atol=1e-9
    )
    bench.check_prior(summary, pd.read_csv(bench.active.OUTPUT / "summary.csv"))
    for saved, rebuilt in (
        (summary, bench.summarize(raw)),
        (paired, bench.paired(raw)),
    ):
        pd.testing.assert_frame_equal(
            saved[saved.model == bench.controls.PRIMARY].reset_index(drop=True),
            rebuilt,
            check_dtype=False,
            atol=1e-9,
            rtol=0,
        )


def test_identical_label_budgets_and_evaluation_counts():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    blocks = raw.groupby(bench.active.MATCH)
    assert blocks.size().eq(58).all()
    assert blocks.n.nunique().eq(1).all() and blocks.severe.nunique().eq(1).all()
    selected = raw[raw.method.isin([*bench.semi.METHODS, "random"])]
    assert (
        selected.groupby(bench.active.MATCH + ["labels"])
        .queried_severe.nunique()
        .eq(1)
        .all()
    )
    assert (selected.labels + selected.unlabeled <= 100).all()
    assert (
        selected.accepted + selected.full + selected.empty_count <= selected.n
    ).all()
    # At 20 labels all three augmented rank fractions still select order statistic 19.
    matched = selected[
        (selected.labels == 20) & selected.method.isin(["rank_control", "random"])
    ]
    assert (
        matched.groupby(bench.active.MATCH)[["hits", "size", "accepted", "errors"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
