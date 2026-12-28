import numpy as np
import pandas as pd
import pytest

from modules.diabetic_retinopathy.evaluation import compare_semi_conformal as bench


def test_budget_and_excluded_images():
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.ones(5), 100)
    y = rng.integers(5, size=20)
    calls = []
    first = bench.fit_pool(p, lambda i: calls.append(i) or y[i], 20, 40)
    assert calls == list(range(20))
    p[60:] = np.nan
    assert first == bench.fit_pool(p, y.__getitem__, 20, 40)
    with pytest.raises(ValueError):
        bench.fit_pool(p, y.__getitem__, 20, 81)


def test_hidden_grades_do_not_change_twenty_label_results():
    rng = np.random.default_rng(21)
    p = rng.dirichlet(np.ones(5), 215)
    y = rng.integers(5, size=215)
    pool, test = bench.ac.partition(np.arange(215), 120)
    source = {"sets": {"lac": {"90": 0.8}}}

    def selected():
        rows = list(bench.compare({}, p, y, source, pool, test))
        assert len(rows) == 58
        return [
            r for r in rows if r["labels"] == 20 and r["method"] in bench.semi.METHODS
        ]

    before = selected()
    assert len(before) == 15
    y[pool[20:]] = (y[pool[20:]] + 1) % 5
    assert selected() == before
    with pytest.raises(ValueError):
        list(bench.compare({}, p, y, source, pool, pool[:40]))


def test_pair_signs_and_incomplete_splits():
    rows = []
    for seed in bench.ac.SEEDS:
        for n in (10, 20, 25, 50, 100):
            for name in ("semicp", "random", "active", "rank_control"):
                rows.append(
                    {
                        "seed": seed,
                        "sample": "s",
                        "model": "m",
                        "target": "t",
                        "labels": n,
                        "unlabeled": 100 - n,
                        "method": name,
                        "n": 100,
                        "severe": 5,
                        "hits": 92 if name == "semicp" else 85,
                        "size": 200 if name == "semicp" else 190,
                    }
                )
    df = pd.DataFrame(rows).sample(frac=1, random_state=3)
    contrasts = bench.paired(df)
    assert len(contrasts) == 19
    np.testing.assert_allclose(contrasts.gap_delta, -0.03)
    np.testing.assert_allclose(contrasts.shortfall_delta, -0.05)
    np.testing.assert_allclose(contrasts.size_delta, 0.10)
    with pytest.raises(ValueError):
        bench.paired(df[df.seed != 100])
