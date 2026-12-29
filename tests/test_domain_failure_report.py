import csv
from collections import defaultdict

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_domain_failure as study


def test_field_report_matches_paired_inputs_and_historical_results():
    root = study.frames.OUTPUT
    result = study.oof.study.read(root / "comparison.json")
    previous = study.oof.study.read(study.old.cohort.OUTPUT / "confusion.json")
    cohorts = result["cohorts"]
    rows = defaultdict(list)
    with (root / "runs.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            group = row.pop("cohort")
            rows[group].append(
                {k: v if k == "method" else float(v) for k, v in row.items()}
            )
    assert set(rows) == set(cohorts) == {"both", *study.VIEWS, *study.TARGETS}
    assert result["replayed"] == 135
    for name, record in cohorts.items():
        means = record["means"]
        assert len(rows[name]) == 45
        assert study.old.prior.base.summarize(rows[name]) == means
        if name not in study.VIEWS:
            assert study.replay(name, rows[name], record["confusion"], previous) == 45
            assert (
                record["confusion"] == previous["deepdrid" if name == "both" else name]
            )
        else:
            assert record["sample"] == cohorts["both"]["sample"]
        parts = record["grade_zero"]
        assert sum(parts.values()) == pytest.approx(1)
        n = record["sample"]["patients"]
        for method, m in means.items():
            confusion = np.asarray(record["confusion"][method])
            np.testing.assert_allclose(
                confusion.sum(1), record["sample"]["patient_grades"]
            )
            assert m["dino_patients"] == {"atto": 0, "dino": n}.get(
                method, n - n * 4 // 5
            )
            assert m["zero_recall"] == pytest.approx(
                confusion[0, 0] / confusion[0].sum()
            )
            assert m["zero_recall"] <= 1 - parts["both_wrong"] + 1e-12
            assert m["patient_error"] == pytest.approx(1 - confusion.trace() / n)
    for site, methods in result["decomposition"].items():
        for policy, metrics in methods.items():
            for key, item in metrics.items():
                gap = (
                    cohorts[site]["means"][policy][key]
                    - cohorts["both"]["means"][policy][key]
                )
                assert gap == pytest.approx(sum(item["components"].values()))
                assert gap == pytest.approx(sum(map(sum, item["by_grade"].values())))
    for policy, contrasts in result["bootstrap"].items():
        for name, metrics in contrasts.items():
            for key, item in metrics.items():
                values = {
                    site: np.array([r[key] for r in block if r["method"] == policy])
                    for site, block in rows.items()
                }
                same = (values["field1"] + values["field2"]) / 2
                delta = (
                    same - values["both"]
                    if name == "field_change"
                    else values[name] - same
                )
                np.testing.assert_allclose(item["per_seed"], delta, atol=1e-12)
                assert item["delta"] == pytest.approx(delta.mean())
                assert item["draws"] == 2000 and item["ci95"][0] <= item["ci95"][1]
