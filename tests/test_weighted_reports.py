"""Audit matched predictions and overlap diagnostics from the published totals."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import compare_weighted as bench


def test_rebuild_weighted_and_replay_previous():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    summary = pd.read_csv(bench.OUTPUT / "summary.csv")
    pairs = pd.read_csv(bench.OUTPUT / "paired.csv")
    assert (len(raw), len(summary), len(pairs)) == (8400, 1680, 168)
    assert set(summary.model) == set(bench.controls.MODELS)
    assert not summary.duplicated(bench.semi.KEYS).any()
    bench.verify(summary, pd.read_csv(bench.semi.OUTPUT / "summary.csv"))
    for saved, rebuilt in [(summary, bench.summarize(raw)), (pairs, bench.paired(raw))]:
        pd.testing.assert_frame_equal(
            saved[saved.model == bench.controls.PRIMARY].reset_index(drop=True),
            rebuilt,
            check_dtype=False,
            atol=1e-9,
            rtol=0,
        )


def test_no_target_labels_and_valid_overlap():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    weighted = raw[raw.method.str.startswith("wcp_")]
    assert weighted.labels.eq(0).all() and weighted.queried_severe.isna().all()
    assert set(weighted.unlabeled) == set(bench.BUDGETS)
    assert weighted.groupby(bench.active.MATCH).size().eq(12).all()
    assert weighted.ess.between(1 - 1e-9, 280 + 1e-9).all()
    for key in set(bench.DIAGNOSTICS) - {"ess"}:
        assert weighted[key].between(0, 1).all()
    assert (weighted.infinite_fraction <= weighted.full / weighted.n + 1e-10).all()
    assert (weighted.largest_weight * weighted.ess >= 1 - 1e-9).all()
    assert (weighted.infinite_fraction * 0.1 <= weighted.query_mass + 1e-9).all()
    cols = [*bench.active.MATCH, "unlabeled"]
    for method in ("wcp_probability", "wcp_embedding"):

        def auc(name):
            return weighted[weighted.method == name].set_index(cols).domain_auc

        np.testing.assert_allclose(auc(method), auc(method + "_clip"))
