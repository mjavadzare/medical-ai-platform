import numpy as np
import pandas as pd
import pytest

from modules.diabetic_retinopathy.evaluation import compare_weighted as bench


def test_unlabeled_budget_and_no_target_overlap():
    rng = np.random.default_rng(9)
    src, cal, p = [rng.dirichlet(np.ones(5), n) for n in (100, 100, 200)]
    scores = 1 - cal[:, 0]
    pool = np.arange(100)
    test = np.arange(100, 200)
    reps = {"probability": (src, cal, p)}
    rows = list(bench.weighted(scores, reps, pool, test))
    assert len(rows) == 6
    p[20:100] = p[20:100, ::-1]
    repeat = list(bench.weighted(scores, reps, pool, test))
    for i in (0, 1):
        assert rows[i][1] == 20
        np.testing.assert_array_equal(rows[i][2], repeat[i][2])
        assert rows[i][3] == repeat[i][3]
    assert rows[-1][3] != repeat[-1][3]
    with pytest.raises(ValueError):
        list(bench.weighted(scores, reps, pool, test - 1))


def test_contrasts_align_on_seed_and_separate_shortfall():
    rows = []
    for seed in bench.ac.SEEDS:
        for name, n, u in (*bench.REFERENCES, ("wcp_probability", 0, 100)):
            weighted = name == "wcp_probability"
            rows.append(
                {
                    "target": "ddr",
                    "sample": "full",
                    "model": "m",
                    "seed": seed,
                    "method": name,
                    "labels": n,
                    "unlabeled": u,
                    "n": 100,
                    "severe": 40,
                    "size": 250 if weighted else 200,
                    "hits": 92 if weighted else 83,
                }
            )
    df = pd.DataFrame(rows).sample(frac=1, random_state=3)
    paired = bench.paired(df)
    assert len(paired) == 7
    for key, value in {
        "gap": -0.05,
        "shortfall": -0.07,
        "coverage": 0.09,
        "size": 0.5,
    }.items():
        np.testing.assert_allclose(paired[key + "_delta"], value)
    with pytest.raises(ValueError):
        bench.paired(df.iloc[1:])
