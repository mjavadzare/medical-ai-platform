"""Independently reconstruct source budgets and projected multiplier histories."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports"


def test_training_limits_and_updates():
    d = json.loads((ROOT / "risk_kd/training.json").read_text(encoding="utf8"))
    previous = json.loads((ROOT / "domain_kd/training.json").read_text(encoding="utf8"))
    assert d["reference"] == previous["runs"]
    assert d["teacher"] == previous["teacher"]["logits"]
    assert d["config"]["baseline"] == previous["config"]
    assert len(d["runs"]) == 25
    assert len({v["fingerprint"]["weights"] for v in d["runs"].values()}) == 25
    for seed in [10, 20, 30, 40, 50]:
        base = d["runs"][f"fixed_{seed}"]
        for arm, factors in d["config"]["limits"].items():
            run = d["runs"][f"{arm}_{seed}"]
            assert run["reference"] == base["reference"]
            assert run["epochs"][:10] == base["epochs"][:10]
            assert len(run["epochs"]) == 30
            for col, factor in enumerate(factors):
                limit = run["limits"][col]
                if factor is None:
                    assert limit is None and run["met"][col] is None
                else:
                    assert limit == pytest.approx(run["reference"][col] * factor)
                    assert run["met"][col] == (run["epochs"][-1]["risks"][col] <= limit)
                expected = 0.0
                for epoch, step in enumerate(run["epochs"], 1):
                    assert 0 <= step["risks"][col] <= 1
                    assert step["multipliers"][col] == pytest.approx(expected, abs=1e-6)
                    if epoch >= 10:
                        if arm == "fixed":
                            expected = float(col == 0)
                        elif limit is not None:
                            expected = np.clip(
                                expected + 5 * (step["risks"][col] - limit), 0, 10
                            )
