"""Audit tracked summaries without a feature cache or downloaded weights."""

import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_foundation import (
    OUTPUT,
    READOUTS,
    REFERENCE,
    SCALE_REF,
    SCALED,
    SEEDS,
    arms,
    prior,
    qualifies,
    read_report,
)


def test_all_foundation_summaries_and_selection():
    data = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    old = json.loads((prior.OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    assert data["partition"] == "val/primary"
    assert data["split_sha256"] == old["split_sha256"]
    assert data["counts"] == old["counts"]
    assert data["n_train"] == 2229 and data["n"] == 560
    assert data["n_ge3"] == 69 and data["eligible"] == 530
    assert set(data["diagnostics"]) == set(READOUTS)
    methods = data["methods"]
    for name, row in old["methods"].items():
        assert row["mean"] == methods[name]["mean"]
    candidates = []
    assert len(methods) == 86
    for readout in READOUTS:
        trained = read_report(readout)
        assert trained["features"] == data["diagnostics"][readout]["features"]
        for arm in arms(readout):
            name = f"{readout}_{arm}"
            row = methods[name]
            study = trained["arms"][arm]
            assert study["spec"]["train_key"]["split_sha256"] == data["split_sha256"]
            assert row["readout"] == readout and row["recipe"] == arm
            for seed, run, fit in zip(SEEDS, row["runs"], study["runs"], strict=True):
                assert seed == run["seed"] == fit["seed"]
                matrix = np.array(fit["validation"]["confusion"])
                np.testing.assert_array_equal(matrix.sum(1), [287, 56, 148, 27, 42])
                f1 = 2 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1))
                assert run["macro_f1"] == pytest.approx(f1.mean())
                distance = np.abs(np.arange(5)[:, None] - np.arange(5))
                assert run["mae"] == pytest.approx((distance * matrix).sum() / 560)
                assert run["miss3"] == matrix[3:, :3].sum()
            for k in row["runs"][0].keys() - {"seed"}:
                assert row["mean"][k] == pytest.approx(
                    np.mean([r[k] for r in row["runs"]])
                )
            if arm == SCALED:
                assert "qualifies" not in row
                control = REFERENCE if name == SCALE_REF else SCALE_REF
            else:
                control = arm
                assert row["qualifies"] == qualifies(
                    row["mean"], methods[REFERENCE]["mean"]
                )
                if row["qualifies"]:
                    candidates.append(name)
            intervals = row["paired_delta_95"][control]
            assert set(intervals) == {"mae", "ap3", "macro_f1", "primary", "drift3"}
            assert all(lo <= hi for lo, hi in intervals.values())
    assert data["selection"] == max(
        candidates,
        key=lambda n: (methods[n]["mean"]["macro_f1"], methods[n]["mean"]["ap3"]),
        default=REFERENCE,
    )
