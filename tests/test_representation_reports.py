"""Verify the aggregate study without caches or UMAP dependencies."""

import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reports" / "representation"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf8"))


def test_counts_folds_and_paired_contrasts():
    old = read("../grade_zero/comparison")["sites"]
    probes = read("probes")
    assert probes["draws"] == 2000 and probes["C"] == 0.01
    assert probes["sites"].keys() == old.keys()
    for site, block in probes["sites"].items():
        assert block["counts"] == old[site]["counts"]
        assert set(block["probes"]) == {"convnextv2", "dinov3"}
        for probe in block["probes"].values():
            assert len(probe["folds"]) == 5
            avg = probe["means"]
            assert (
                ("matched_local" in avg)
                == ("matched_source" in avg)
                == (not site.endswith("_strict"))
            )
            for k, v in avg.items():
                assert 0 <= v <= 1
                assert v == pytest.approx(mean(f[k] for f in probe["folds"]))
            assert probe["gap"] == pytest.approx(avg["local"] - avg["source"])
            assert -1 <= probe["ci95"][0] <= probe["ci95"][1] <= 1
            assert set(probe["splits"]) == {"10", "20", "30", "40", "50"}


def test_similarity_metrics_and_sensitivity():
    metrics = read("geometry")
    sites = read("probes")["sites"]
    assert set(metrics["geometry"]) == set(sites) | {"training", "validation"}
    for entry in metrics["geometry"].values():
        assert -1 <= entry["cka"] <= 1 and -1 <= entry["shuffle"] <= 1
        for enc in ("convnextv2", "dinov3"):
            assert 1 <= entry[enc + "_rank"] <= 99.00001
            assert 0 <= entry[enc + "_pc1"] <= 1
    assert metrics["sites"].keys() == sites.keys()
    for site, encoders in metrics["sites"].items():
        for fields in encoders.values():
            assert len(fields) == 2 and sites[site]["counts"][0] >= 50
            for row in fields:
                assert row["bandwidth_squared"] > 0
                assert all(0 <= v <= 1 for v in row["domain"].values())
                for key in ("within", "cross"):
                    assert row[key]["coral"] >= 0 and -2 <= row[key]["mmd2"] <= 2
    check = read("sensitivity")
    strict = sites["tianjin_strict"]
    assert check["counts"] == strict["counts"] and check["draws"] == 100
    for name, block in check["local"].items():
        assert block["quantiles"] == sorted(block["quantiles"])
        assert 0 <= block["at_or_below"] <= 100
        assert block["observed"] == pytest.approx(
            strict["probes"][name]["means"]["local"]
        )
