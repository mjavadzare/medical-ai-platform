import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import matched_referral as ref


def test_stable_ties_at_floor_budget():
    np.testing.assert_array_equal(ref.accept(np.ones(6)), [1, 1, 1, 1, 0, 0])
    y = np.arange(5)
    p = np.eye(5)[[0, 1, 2, 0, 0]]
    row = ref.metrics(y, p, y, y[::-1])
    assert row["agreement"] == 0.6
    assert row["errors"] == row["severe_misses"] == 1


def test_equal_workloads_in_saved_table():
    df = pd.read_csv(ref.bench.OUTPUT / "matched80.csv")
    assert len(df) == 78
    for site, n in {"aptos": 280, "ddr": 215, "messidor2": 216}.items():
        group = df[df.site == site]
        assert len(group) == 26 and group.retained.eq(n * 4 // 5).all()
        assert group.severe_misses.le(group.errors).all()
