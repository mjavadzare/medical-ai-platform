import csv
from collections import defaultdict

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_robust as study


@pytest.mark.parametrize("name", ["comparison", "stress"])
def test_all_robust_arms_and_paired_changes(name):
    read = study.oof.study.read
    root = study.banks.OUTPUT
    report = read(root / f"{name}.json")
    prior = read(study.old.frames.OUTPUT / "comparison.json")["cohorts"]
    stress = read(study.old.frames.OUTPUT / "stress.json")
    assert report["config"] == study.train.CONFIG
    assert report["locks"] == study.frozen.LOCK
    records = defaultdict(list)
    with (root / f"{name}.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r.pop("site"), r.pop("arm"))
            records[key].append(
                {k: v if k == "method" else float(v) for k, v in r.items()}
            )
    sites = (
        set(study.SITES)
        if name == "comparison"
        else {f"{k}_field{i}" for k in study.stress.KINDS for i in (1, 2)}
    )
    assert set(report["sites"]) == sites
    assert len(records) == len(sites) * 6
    for site, block in report["sites"].items():
        n = block["sample"]["patients"]
        n0 = block["sample"]["patient_grades"][0]
        severe = sum(block["sample"]["patient_grades"][3:])
        outcomes = block["outcomes"]
        original = outcomes["original"]
        study.check(site, original["means"], original.get("confusion"), prior, stress)
        for arm in ("original", *study.train.ARMS):
            rows = records[site, arm]
            assert len(rows) == 45
            means = study.frozen.prior.base.summarize(rows)
            assert means == outcomes[arm]["means"]
            errors = outcomes[arm]["grade_zero"]
            assert sum(errors.values()) == pytest.approx(1.0)
            for method, m in means.items():
                assert m["zero_recall"] <= 1 - errors["both_wrong"] + 1e-12
                if name == "comparison":
                    matrix = np.array(outcomes[arm]["confusion"][method])
                    np.testing.assert_allclose(
                        matrix.sum(1), block["sample"]["patient_grades"]
                    )
                    assert m["zero_recall"] == pytest.approx(matrix[0, 0] / n0)
                    assert m["patient_error"] == pytest.approx(1 - matrix.trace() / n)
            for row in rows:
                assert row["dino_patients"] == {"atto": 0, "dino": n}.get(
                    row["method"], n - n * 4 // 5
                )
                assert row["patient_cost"] == pytest.approx(
                    row["patient_error"] + 4 * row["patient_misses"] / n
                )
        if name == "stress":
            continue
        paired = block["paired_consistent_minus"]
        assert set(paired) == {"original", "mixture"}
        denominators = {
            "severe_miss_rate": ("patient_misses", severe),
            "overcall_rate": ("patient_overcalls", n - severe),
        }
        contrasts = [(study.train.PRIMARY, k, v) for k, v in paired.items()]
        if site in study.old.TARGETS:
            posthoc = block["posthoc_geometry_minus"]
            assert set(posthoc) == {"original", study.train.PRIMARY}
            contrasts.extend(("geometry", k, v) for k, v in posthoc.items())
        for arm_name, control, changes in contrasts:
            for metric in study.metrics.KEYS:
                key, divisor = denominators.get(metric, (metric, 1))
                candidate, reference = [
                    np.array(
                        [r[key] for r in records[site, arm] if r["method"] == "patient"]
                    )
                    for arm in (arm_name, control)
                ]
                expected = (candidate - reference) / divisor
                item = changes[metric]
                np.testing.assert_allclose(item["per_seed"], expected, atol=1e-12)
                assert item["delta"] == pytest.approx(expected.mean())
                assert item["draws"] == 2000 and item["ci95"][0] <= item["ci95"][1]
