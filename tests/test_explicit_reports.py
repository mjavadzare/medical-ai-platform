"""Independent aggregate audit without access to image-level data."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

OUT = Path(__file__).resolve().parents[1] / "reports" / "explicit_lesions"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def test_mask_split_and_thresholds():
    training = read("training.json")
    masks = read("masks.json")
    assert training["inputs"]["masks"] == masks
    assert [masks["splits"][k]["retained"] for k in ("train", "test")] == [52, 26]
    for i, k in enumerate(masks["labels"]):
        data = training["localization"][k]
        assert data["ap"] == pytest.approx(np.mean(data["runs"]))
        assert data["prevalence"] == pytest.approx(
            masks["splits"]["test"]["positive_tiles"][i] / (26 * 64)
        )
    for queues in training["arms"].values():
        for r in queues.values():
            a, b = r["selected"], r["baseline"]
            assert a["feasible"] and a["patient_cost"] <= b["patient_cost"]
            assert a["overcall_rate"] <= b["overcall_rate"] + 0.02 + 1e-12
            assert a["severe_to_zero"] <= b["severe_to_zero"]


def test_matched_screens_and_replay():
    old = read("../lesion_specialist/comparison.json")["sites"]
    report = read("comparison.json")
    assert report["draws"] == 2000 and report["sites"].keys() == old.keys()
    with (OUT / "runs.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["site"], r["method"], int(r["seed"])): r for r in rows}
    assert len(index) == len(rows) == 6 * 5 * 29
    for site, r in report["sites"].items():
        n = sum(r["counts"])
        high = sum(r["counts"][3:])
        m = r["methods"]
        assert all(m[k] == v for k, v in old[site]["methods"].items())
        for name, mean in m.items():
            runs = [index[site, name, i] for i in range(10, 51, 10)]
            for key, value in mean.items():
                if key != "confusion":
                    assert value == pytest.approx(
                        np.mean([float(row[key]) for row in runs])
                    )
            for row in runs:
                mat = np.array(
                    [[int(row[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                )
                np.testing.assert_array_equal(mat.sum(1), r["counts"])
                assert int(row["referred"]) == (n + 4) // 5
                assert mat[3:, :3].sum() == pytest.approx(
                    high * float(row["severe_miss_rate"])
                )
                assert mat[:3, 3:].sum() == pytest.approx(
                    (n - high) * float(row["overcall_rate"])
                )
                assert (n - mat.trace() + 4 * mat[3:, :3].sum()) / n == pytest.approx(
                    float(row["patient_cost"])
                )
        for key, bounds in r["paired_vs_weak"].items():
            assert bounds["delta"] == pytest.approx(
                m["adjusted"][key] - m["complementary"][key]
            )
        for key, value in r["max_abs_proxy_correlation"].items():
            assert 0 <= value <= 1 and key in r["diagnostics"]
