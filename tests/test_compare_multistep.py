import pytest

from modules.diabetic_retinopathy.evaluation.compare_multistep import (
    PRIOR,
    assess,
    choose,
    references,
)
from modules.diabetic_retinopathy.training.train_grl import ALTERNATING


def test_references_keep_strength_and_recipe_matched():
    assert references("alt5_paired_grl05") == {
        "one": "alt1_paired_grl05",
        "simultaneous": "paired_grl05",
        "zero": "paired_control",
        "prior": PRIOR,
    }
    assert "one" not in references("alt1_paired_grl05")
    for name, (base, k) in ALTERNATING.items():
        refs = references(name)
        assert refs["simultaneous"] == base
        assert (k == 5) == ("one" in refs)


@pytest.mark.parametrize("reference", ["one", "zero", "simultaneous", "prior"])
def test_lower_gap_alone_cannot_replace_prior(reference):
    name = "alt5_plain_grl20"
    refs = references(name)
    base = {
        "macro_f1": 0.6,
        "auroc": 0.96,
        "hidden_probe": 0.94,
        "gray_96": 0.05,
        "scale": 0.07,
        "primary": 0.06,
        "probe_gap": 0.2,
    }
    methods = {
        key: {"mean": base.copy(), "replacement": False}
        for key in (*ALTERNATING, *refs.values())
    }
    candidate = {
        **base,
        "hidden_probe": 0.91,
        "gray_96": 0.04,
        "scale": 0.06,
        "primary": 0.05,
        "probe_gap": 0.02,
    }
    methods[name]["mean"] = candidate
    methods[name].update(assess(name, methods))
    assert choose(methods) == name
    methods[refs[reference]]["mean"]["gray_96"] = 0.04
    methods[name].update(assess(name, methods))
    assert choose(methods) == PRIOR
    methods[refs[reference]]["mean"]["gray_96"] = 0.05
    candidate["hidden_probe"] = 0.95
    assert not assess(name, methods)["replacement"]
