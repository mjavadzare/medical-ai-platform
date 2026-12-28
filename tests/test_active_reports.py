"""Audit the published summaries using only aggregate, per-split counts."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import compare_active as bench
from modules.diabetic_retinopathy.evaluation import compare_adaptive as prior
from modules.diabetic_retinopathy.evaluation import tta_controls as controls


def test_reconstruct_and_compare_to_adaptive_benchmark():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    table = pd.read_csv(bench.OUTPUT / "summary.csv")
    pairs = pd.read_csv(bench.OUTPUT / "paired.csv")
    assert len(raw) == 3360 and len(table) == 672 and len(pairs) == 144
    assert set(table.model) == set(controls.MODELS)
    assert set(table.splits) == {30}
    assert table.at_target.between(0, 30).all()
    assert (table.mean_abs_gap + 1e-9 >= (table.coverage - 0.90).abs()).all()
    for saved, reconstructed in [
        (table, bench.summarize(raw)),
        (pairs, bench.paired(raw)),
    ]:
        pd.testing.assert_frame_equal(
            saved[saved.model == controls.PRIMARY].reset_index(drop=True),
            reconstructed,
            check_dtype=False,
            rtol=0,
            atol=1e-9,
        )
    bench.verify_replay(table, pd.read_csv(prior.OUTPUT / "summary.csv"))


def test_paired_splits_and_active_ablation():
    raw = pd.read_csv(bench.OUTPUT / "primary_splits.csv")
    assert raw.groupby(bench.MATCH).size().eq(28).all()
    assert raw.groupby(bench.MATCH).n.nunique().eq(1).all()
    assert raw.groupby(bench.MATCH).severe.nunique().eq(1).all()
    assert (raw.queried_severe.fillna(0) <= raw.labels).all()
    assert np.array_equal(raw.queried_severe.isna(), raw.method == "source")
    cols = [*bench.MATCH, "labels"]

    def labels(method):
        return raw.loc[raw.method == method].set_index(cols).queried_severe

    assert labels("active").equals(labels("unweighted"))
    for _, group in raw.groupby([*bench.MATCH, "method"]):
        if len(group) > 1:
            assert group.sort_values("labels").queried_severe.is_monotonic_increasing
