"""Audit committed streams, matched baselines and combined CSV without images."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation.compare_tta import records
from modules.diabetic_retinopathy.evaluation.tta_controls import (
    MODELS,
    OUTPUT,
    PRIMARY,
    historical,
)
from modules.diabetic_retinopathy.training.mitigation import SEEDS


def test_tta_comparison():
    report = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    prior = historical()
    assert report["primary"] == PRIMARY
    assert report["split_sha256"] == prior["split_sha256"]
    assert report["draws"] == 1000 and report["batch"] == online.BATCH
    assert report["seeds"] == list(SEEDS) and report["orders"] == list(online.ORDERS)
    for key in ("prior", "step", "decay"):
        assert report[key] == getattr(online, key.upper())
    assert set(report["targets"]) == {"messidor2", "ddr"}
    for target, data in report["targets"].items():
        original = prior["targets"][target]
        assert data["audit"] == original["audit"]
        assert set(data["methods"]) == set(MODELS)
        for name, arms in data["methods"].items():
            assert set(arms) == set(online.METHODS)
            frozen = original["methods"][name]
            for method, arm in arms.items():
                runs = arm["runs"]
                assert [(r["seed"], r["order"]) for r in runs] == [
                    (s, o) for s in SEEDS for o in online.ORDERS
                ]
                for k, v in arm["mean"].items():
                    assert np.isfinite(v)
                    assert np.mean([r["scores"][k] for r in runs]) == pytest.approx(v)
                np.testing.assert_allclose(
                    np.array(arm["mean_confusion"]).sum(1),
                    data["audit"]["clean_grades"],
                )
                for i, o in enumerate(online.ORDERS):
                    assert arm["order_f1"][i] == pytest.approx(
                        np.mean(
                            [r["scores"]["macro_f1"] for r in runs if r["order"] == o]
                        )
                    )
                if method == "static":
                    for k, v in frozen["mean"].items():
                        assert arm["mean"][k] == pytest.approx(v, abs=1e-10)
                    assert np.ptp(arm["order_f1"]) == pytest.approx(0.0)
        a = data["methods"][PRIMARY]
        contrast = data["mean_minus_static"]
        assert contrast["delta"] == pytest.approx(
            a["mean"]["mean"]["macro_f1"] - a["static"]["mean"]["macro_f1"]
        )
        lo, hi = contrast["interval_95"]
        assert -1 <= lo <= hi <= 1
    rows = list(records(prior, report["targets"]))
    assert len(rows) == len({(r["model"], r["adaptation"]) for r in rows}) == 107
    with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in row.items()} for row in rows
        ]
