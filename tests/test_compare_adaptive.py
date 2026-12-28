import numpy as np
import pandas as pd
import pytest

from modules.diabetic_retinopathy.evaluation import compare_adaptive as bench
from modules.diabetic_retinopathy.evaluation import conformal as cp


def example():
    rng = np.random.default_rng(99)
    y = rng.integers(5, size=160)
    p = rng.dirichlet(np.ones(5), len(y))
    spec = bench.local(p[:40], y[:40], cp.candidates(1 - p[:40].max(1)))
    spec["previous"] = {"confidence": 0.5}
    return p, y, spec


def test_skip_unused_labels_and_pair_arms():
    p, y, spec = example()
    pool = np.arange(100)
    test = np.arange(100, 160)
    a = list(bench.compare(p, y, spec, pool, test))
    assert len(a) == 36
    assert all(r["n"] == 60 for _, _, _, r in a)
    y[50:100] = 0
    b = list(bench.compare(p, y, spec, pool, test))
    assert [r for r in a if r[1] <= 50] == [r for r in b if r[1] <= 50]
    with pytest.raises(ValueError):
        list(bench.compare(p, y, spec, pool, test - 1))


def test_sparse_calibration_and_undefined_rates():
    p, y, spec = example()
    y[:] = 0
    df = pd.DataFrame(bench.trials("test", "model", p, y, np.ones(len(p), bool), spec))
    tab = bench.summarize(df)
    assert len(tab) == 72
    assert tab.severe_miss.isna().all()
    small = tab[tab.labels == 10]
    assert (small.loc[small.method == "crc10", "fallback_splits"] == 30).all()
    assert small.loc[small.method == "confidence20", "error"].isna().all()
    assert small.coverage_4.isna().all()
    with pytest.raises(ValueError):
        bench.summarize(df.iloc[1:])


def test_minimum_window_and_singleton_denominators():
    y = np.zeros(60, dtype=int)
    members = np.zeros((60, 5), dtype=bool)
    members[:30, 0] = True
    members[30:, 1] = True
    row = bench.set_counts(y, y, members)
    assert row["hits"] == row["accepted"] == 30
    assert row["worst30"] == 0
    assert row["errors"] == 0
