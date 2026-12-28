import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import idrid


def test_input_overlap_and_hash_candidates():
    images = [
        Image.fromarray(np.full((224, 224, 3), v, dtype=np.uint8)) for v in (55, 60)
    ]
    table = pd.DataFrame({"rgb_sha256": ["unused"], "phash": ["ffffffffffffffff"]})
    report = idrid.audit(images, table)
    assert report["phash_within_clean"] == 1
    assert (
        report["ordered_rgb_sha256"]
        != idrid.audit(images[::-1], table)["ordered_rgb_sha256"]
    )
    with pytest.raises(ValueError, match="duplicate"):
        idrid.audit(images * 2, table)
    table["rgb_sha256"] = idrid.fingerprints(images[1])[0]
    with pytest.raises(ValueError, match="duplicate"):
        idrid.audit(images, table)
    assert idrid.candidate_pairs([0], [15, 31]) == 1


def test_cache_rejects_wrong_encoder_and_row_order(tmp_path, monkeypatch):
    monkeypatch.setattr(idrid, "LOCAL", tmp_path)
    info = {"ordered_rgb_sha256": "a", "n": 2}
    x = torch.zeros(2, 768)
    path = tmp_path / "dinov3.pt"
    for name in ("dinov2", "dinov3"):
        torch.save({"key": idrid.cache_key(name, info), "x": x}, path)
        if name == "dinov2":
            with pytest.raises(ValueError, match="Stale"):
                idrid.load("dinov3", info)
    assert torch.equal(idrid.load("dinov3", info), x)
    with pytest.raises(ValueError, match="Stale"):
        idrid.load("dinov3", {**info, "ordered_rgb_sha256": "b"})


def test_wrong_class_counts_fail_before_feature_extraction(monkeypatch):
    monkeypatch.setattr(idrid, "read_source", lambda *args: [(None, 0)])
    with pytest.raises(ValueError, match="count"):
        idrid.cohort()


def test_concordant_and_conflicting_duplicates():
    ims = [Image.new("RGB", (2, 2), v) for v in (1, 2, 3, 2, 1)]
    keep, groups = idrid.representatives(ims, [0, 2, 1, 2, 3], ["train"] * 4 + ["test"])
    assert keep.tolist() == [False, True, True, False, False]
    assert [g["excluded"] for g in groups] == [2, 1]
