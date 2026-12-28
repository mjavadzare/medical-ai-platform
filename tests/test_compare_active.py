import numpy as np
import pandas as pd
import pytest

from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_active as bench
from modules.diabetic_retinopathy.evaluation import compare_adaptive as prior


def test_matched_and_random_replay():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(5), 180)
    y = rng.integers(5, size=180)
    pool, test = ac.partition(np.arange(180), 110)
    source = prior.local(p[:50], y[:50], list(np.linspace(0.1, 1, 10)))
    source["previous"] = {"confidence": 0.5}
    rows = list(bench.compare(p, y, source, pool, test))
    assert len(rows) == 28
    old = {(m, n, d): row for m, n, d, row in prior.compare(p, y, source, pool, test)}
    for m, n, d, k, row in rows:
        if m in ("random", "source") and n != 20:
            assert row == old["lac", n, d]
        if d:
            assert row == old[m, n, d]
        assert row["n"] == 80
    with pytest.raises(ValueError):
        list(bench.compare(p, y, source, pool, pool[:40]))


def test_paired_contrasts_align_by_seed_and_reject_gaps():
    df = pd.DataFrame(
        [
            {
                "model": "m",
                "sample": "full",
                "target": "a",
                "seed": i,
                "method": method,
                "labels": n,
                "n": 100,
                "hits": hits,
                "size": size,
            }
            for i in ac.SEEDS
            for method, hits, size, ns in [
                ("active", 91, 200, [10, 20]),
                ("random", 88, 230, [10, 20, 50, 100]),
            ]
            for n in ns
        ]
    ).sample(frac=1, random_state=3)
    paired = bench.paired(df)
    assert len(paired) == 6
    assert np.allclose(paired.gap_delta, -0.01)
    assert np.allclose(paired.size_delta, -0.3)
    with pytest.raises(ValueError):
        bench.paired(df.iloc[1:])
