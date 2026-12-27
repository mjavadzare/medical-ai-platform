"""Check the published comparison against the independent per-arm summaries."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_ordinal import (
    EARLIER,
    PREVIOUS,
    PRIOR,
    qualifies,
)
from modules.diabetic_retinopathy.training.train_ordinal import (
    METHODS,
    OUTPUT,
    SEEDS,
    spec,
)


def test_report_matches_controls_and_confusions():
    study = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    prior = json.loads((PREVIOUS / "comparison.json").read_text(encoding="utf-8"))
    assert study["split_sha256"] == prior["split_sha256"]
    assert study["partition"] == "val/primary"
    assert study["n"] == 560 and study["n_ge3"] == 69
    methods = study["methods"]
    assert set(methods) == set(EARLIER) | set(METHODS)
    for name in EARLIER:
        for metric, value in prior["methods"][name]["mean"].items():
            assert methods[name]["mean"][metric] == value
    distance = np.abs(np.arange(5)[:, None] - np.arange(5))
    candidates = []
    for name, (control, _) in METHODS.items():
        report = json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))
        assert report["config"] == spec(name)
        assert report["train_key"]["split_sha256"] == study["split_sha256"]
        row = methods[name]
        assert row["control"] == control
        for seed, run, ref in zip(SEEDS, row["runs"], report["runs"], strict=True):
            assert seed == run["seed"] == ref["seed"]
            matrix = np.array(ref["validation"]["confusion"])
            np.testing.assert_array_equal(matrix.sum(1), [287, 56, 148, 27, 42])
            assert run["mae"] == pytest.approx((matrix * distance).sum() / study["n"])
            assert run["miss3"] == matrix[3:, :3].sum()
            assert run["miss3_to_lt2"] == matrix[3:, :2].sum()
            assert run["specificity3"] == pytest.approx(matrix[:3, :3].sum() / 491)
            assert run["sensitivity3"] == pytest.approx(matrix[3:, 3:].sum() / 69)
        for k in row["runs"][0].keys() - {"seed"}:
            assert row["mean"][k] == pytest.approx(np.mean([r[k] for r in row["runs"]]))
        passed = qualifies(
            row["mean"], methods[control]["mean"], methods[PRIOR]["mean"]
        )
        assert row["qualifies"] == passed
        if passed:
            candidates.append((row["mean"]["mae"], -row["mean"]["ap3"], name))
    assert study["selection"] == (min(candidates)[2] if candidates else PRIOR)
