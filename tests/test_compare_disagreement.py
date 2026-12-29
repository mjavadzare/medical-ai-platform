from collections import defaultdict

import numpy as np

from modules.diabetic_retinopathy.evaluation import compare_disagreement as trial


def test_transitions_only_count_selected_patients():
    y = np.array([[4, 0], [3, 1], [3, 1], [4, 2]])
    a = trial.hm.losses(y, y, np.array([2, 3, 3, 1]))
    b = trial.hm.losses(y, y, np.array([4, 1, 1, 4]))
    counts = trial.transitions(a, b, np.array([True, True, False, False]))
    assert counts == {
        "dino_patients": 2,
        "sent_conflicts": 1,
        "repaired_misses": 1,
        "introduced_misses": 1,
        "lower_cost": 1,
        "higher_cost": 1,
    }


def test_scores_ignore_fallback_and_labels_and_keep_budget():
    rng = np.random.default_rng(101)

    def pair():
        return rng.dirichlet(np.ones(5), (100, 2)), rng.dirichlet(np.ones(5), 100)

    atto = pair()
    models = {
        name: trial.dr.fit(x, rng.normal(size=100))
        for name, x in trial.dr.features(*atto).items()
    }
    samples = defaultdict(list)
    for _ in range(2):
        y = rng.integers(0, 5, size=(100, 2))
        rows = trial.evaluate_seed(y, atto, pair(), models, 10, samples)
        assert len(rows) == 9
        direct = next(row for row in rows if row["method"] == "direct")
        for row in rows:
            np.testing.assert_allclose(
                row["patient_cost"] - direct["patient_cost"],
                (row["gain_removed"] - row["gain_added"]) / len(y),
                atol=1e-12,
            )
            assert row["dino_patients"] == {"atto": 0, "dino": 100}.get(
                row["method"], 20
            )
            assert (
                row["patient_misses"]
                == rows[0]["patient_misses"]
                - row["repaired_misses"]
                + row["introduced_misses"]
            )
            assert row["lower_cost"] + row["higher_cost"] <= row["dino_patients"]
    for first, second in samples.values():
        np.testing.assert_array_equal(first[0], second[0])
