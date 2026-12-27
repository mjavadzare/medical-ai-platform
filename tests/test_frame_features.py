import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.training import frame_features as ff


def test_cache_is_bound_to_reviewed_partition_and_row_order(tmp_path, monkeypatch):
    frames, fingerprint = ff.partitions()
    assert set(frames) == {"train", "val"}
    assert [len(rows) for rows in frames.values()] == [2229, 560]
    assert set(frames["train"].group_id).isdisjoint(frames["val"].group_id)
    train = frames["train"].iloc[:2]
    with pytest.raises(ValueError):
        ff.identity(train, "val", "original", fingerprint)
    with pytest.raises(ValueError):
        ff.identity(train, "train", "gray_96", fingerprint)
    monkeypatch.setattr(ff, "WORK", tmp_path)
    key = ff.identity(train, "train", "original", fingerprint)
    torch.save({"x": torch.zeros(2, 2048), "key": key}, tmp_path / "train_original.pt")
    assert ff.load_view(train, "train", "original", fingerprint)["key"] == key
    for rows, digest in [(train.iloc[::-1], fingerprint), (train, "wrong")]:
        with pytest.raises(ValueError, match="Stale"):
            ff.load_view(rows, "train", "original", digest)


def test_augmented_views_are_reproducible_and_leave_source_unchanged():
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    rgb[16:-16, 16:-16] = 125
    original = rgb.copy()
    mask = ff.exterior(rgb)
    assert mask.any() and not mask[16:-16, 16:-16].any()

    def view(name):
        return ff.render(rgb, mask, "train", name, np.random.default_rng(10))

    edited = view("background")
    np.testing.assert_array_equal(edited, view("background"))
    np.testing.assert_array_equal(edited[~mask], rgb[~mask])
    assert np.all((edited[mask] >= 12) & (edited[mask] <= 80))
    assert view("scale").shape == rgb.shape
    assert view("scale")[112, 112, 0] == 125
    assert not view("scale")[:6].any()
    np.testing.assert_array_equal(rgb, original)
