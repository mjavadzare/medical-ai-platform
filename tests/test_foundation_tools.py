import pytest
import torch

from modules.diabetic_retinopathy.evaluation import plot_foundation as plot
from modules.diabetic_retinopathy.evaluation import time_foundation as timing


def test_cpu_benchmark_checks_parity_before_timing(monkeypatch):
    monkeypatch.setattr(timing, "WARMUP", 1)
    monkeypatch.setattr(timing, "REPEATS", 3)
    model = torch.nn.Linear(4, 2)
    x = torch.arange(12).float().reshape(3, 4)
    with pytest.raises(AssertionError):
        timing.measure(model, x, model(x) + 1)
    result = timing.measure(model, x, model(x))
    assert result["parameters"] == 10
    assert result["max_abs_error"] == 0
    assert result["p95_ms"] >= result["median_ms"] >= 0


def test_chart_uses_paired_comparisons(tmp_path):
    arms = {}
    for i, readout in enumerate(plot.LABELS):
        for recipe in plot.COLUMNS:
            name = plot.key(readout, recipe)
            arms[name] = {
                "mean": {"macro_f1": 0.55 + i / 100, "ap3": 0.6, "primary": 0.05}
            }
            if recipe == "consistent" and i:
                arms[name]["paired_delta_95"] = {
                    "consistent": {m: [-0.01, 0.06] for m in arms[name]["mean"]}
                }
    assert len(arms) == 42
    assert "consistent" in arms and "resnet50_scaled_consistent" in arms
    path = tmp_path / "plot.png"
    plot.draw({"methods": arms, "n": 100, "seeds": [10]}, path)
    assert path.read_bytes().startswith(b"\x89PNG")
