"""Check the paired transfer report and its historical comparison table."""

import csv

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.compare_domain_generalization import (
    CONTRASTS,
    PRIMARY,
    REFERENCES,
    check_replay,
    previous,
)
from modules.diabetic_retinopathy.evaluation.external_controls import reference
from modules.diabetic_retinopathy.evaluation.plot_domain_generalization import (
    read,
    summary,
)
from modules.diabetic_retinopathy.training import train_domain_generalization as dg


def test_external_report_replays_and_contrasts():
    data = read(dg.OUTPUT / "comparison.json")
    source = dg.read_source(data["aptos_split_sha256"])
    prior = previous(reference(data["aptos_split_sha256"]))
    assert data["cohort"] == prior["cohort"]
    assert data["geometric_review"] == prior["geometric_review"]
    assert data["bootstrap_draws"] == 1000 and data["primary"] == PRIMARY
    methods = data["methods"]
    assert set(methods) == set(source["methods"]) | set(REFERENCES)
    for name, row in methods.items():
        if name in dg.CONTROLS or name in REFERENCES:
            check_replay(row, prior["methods"][dg.CONTROLS.get(name, name)])
        assert [r["seed"] for r in row["runs"]] == list(dg.SEEDS)
        for metric, value in row["mean"].items():
            assert value == pytest.approx(np.mean([r[metric] for r in row["runs"]]))
        for run in row["runs"]:
            cm = np.array(run["confusion"])
            np.testing.assert_array_equal(cm.sum(1), data["cohort"]["clean_grades"])
            assert run["macro_f1"] == pytest.approx(
                np.mean(2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
            )
    assert [(c["candidate"], c["reference"]) for c in data["contrasts"]] == CONTRASTS
    for c in data["contrasts"]:
        a, b = (methods[c[k]]["mean"] for k in ("candidate", "reference"))
        assert set(c["interval_95"]) == set(c["delta"]) == set(a)
        for metric, (lo, hi) in c["interval_95"].items():
            assert np.isfinite([lo, hi]).all() and lo <= hi
            assert c["delta"][metric] == pytest.approx(a[metric] - b[metric])


def test_unique_methods_and_csv():
    source = read(dg.OUTPUT / "source.json")
    target = read(dg.OUTPUT / "comparison.json")
    rows = list(summary(source, target))
    assert len(rows) == len({r["method"] for r in rows}) == 103
    assert {r["dg_arm"] for r in rows if r["dg_arm"]} == set(source["methods"])
    with (dg.OUTPUT / "summary.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.DictReader(stream)) == [
            {k: str(v) for k, v in row.items()} for row in rows
        ]
