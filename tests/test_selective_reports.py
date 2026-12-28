"""Verify decision denominators and the comparison table from public files."""

import csv
import json

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.compare_selective import records
from modules.diabetic_retinopathy.evaluation.fit_selective import OUTPUT, orders
from modules.diabetic_retinopathy.evaluation.selective import LEVELS, RULES


def test_published_results():
    report = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    locks = json.loads((OUTPUT / "locks.json").read_text(encoding="utf-8"))
    prior = json.loads(
        (controls.OUTPUT / "comparison.json").read_text(encoding="utf-8")
    )
    assert prior["split_sha256"] == report["split_sha256"] == locks["split_sha256"]
    assert report["draws"] == 1000 and report["primary"] == controls.PRIMARY
    assert (
        sum(locks["groups"]["fit"]["grades"])
        == sum(locks["groups"]["calibration"]["grades"])
        == 280
    )
    assert locks["groups"]["fit"]["sha256"] != locks["groups"]["calibration"]["sha256"]
    assert set(report["targets"]) == {"messidor2", "ddr"}
    for t, target in report["targets"].items():
        assert target["audit"] == prior["targets"][t]["audit"]
        counts = np.array(target["audit"]["clean_grades"])
        assert set(target["methods"]) == set(controls.MODELS)
        for name, methods in target["methods"].items():
            assert set(methods) == set(online.METHODS)
            for method, arm in methods.items():
                assert arm["orders"] == len(orders(method))
                n = counts.sum() * arm["orders"]
                ref = prior["targets"][t]["methods"][name][method]
                assert arm["individual_f1"] == pytest.approx(ref["mean"]["macro_f1"])
                assert set(arm["rules"]) == set(RULES)
                for rule, r in arm["rules"].items():
                    lock = locks["methods"][name][method]
                    assert 0 <= r["aurc"] <= 1
                    kept = 0
                    for level in LEVELS:
                        key = str(level)
                        assert lock["coverage"][rule][key] <= level / 100
                        point = r["transferred"][key]
                        referred = np.array(point["referred_by_grade"])
                        assert np.all(referred <= counts * arm["orders"])
                        assert kept <= point["kept"] == n - referred.sum()
                        kept = point["kept"]
                        assert point["coverage"] == pytest.approx(kept / n)
                        assert point["kept_misses"] <= min(
                            point["kept_errors"], arm["misses"]
                        )
                        if kept:
                            assert point["risk"] == pytest.approx(
                                point["kept_errors"] / kept
                            )
                        else:
                            assert point["risk"] is None
        a = target["methods"][controls.PRIMARY]["static"]
        for rule, r in a["rules"].items():
            assert len(r["curve"]) == counts.sum()
            assert r["curve"][-1] == pytest.approx(a["full_error"])
            assert np.mean(r["curve"]) == pytest.approx(r["aurc"])
            assert r["curve"][int(0.8 * counts.sum()) - 1] == pytest.approx(
                r["risk_80"]
            )
        diff = a["learned_minus_confidence"]
        assert diff["delta"] == pytest.approx(
            a["rules"]["learned"]["aurc"] - a["rules"]["confidence"]["aurc"]
        )
        lo, hi = diff["interval_95"]
        assert -1 <= lo <= hi <= 1
    expected = list(records(report["targets"]))
    assert len(expected) == 1200
    with (OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) if v is not None else "" for k, v in r.items()} for r in expected
        ]
