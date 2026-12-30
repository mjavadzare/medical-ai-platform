import numpy as np

from modules.diabetic_retinopathy.evaluation import plot_representation as plot
from modules.diabetic_retinopathy.evaluation import representation_sensitivity as checks


def test_plot_rows_match_sites_grades_and_both_encoders():
    cohorts = []
    for i in range(4):
        ids = np.arange(300) + i * 1000
        cohorts.append(
            plot.data.Cohort(
                ids % 5, {k: ids[:, None] + j for j, k in enumerate(plot.data.ENCODERS)}
            )
        )
    x, sites, y = plot.sample(cohorts)
    np.testing.assert_array_equal(np.bincount(sites), [200] * 4)
    for j, k in enumerate(plot.data.ENCODERS):
        ids = x[k][:, 0] - j
        assert len(np.unique(ids)) == 800
        np.testing.assert_array_equal(ids // 1000, sites)
        np.testing.assert_array_equal(ids % 5, y)
    np.testing.assert_array_equal(plot.sample(cohorts)[2], y)


def test_grade_matched_subset_is_without_replacement():
    y = np.repeat(np.arange(5), 100)
    counts = [87, 6, 14, 1, 0]
    ix = checks.subset(y, counts, np.random.default_rng(4))
    assert len(set(ix)) == sum(counts)
    np.testing.assert_array_equal(np.bincount(y[ix], minlength=5), counts)
