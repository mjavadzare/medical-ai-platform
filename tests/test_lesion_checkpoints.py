"""Local checkpoints must preserve order and reject modified training inputs."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
import torch
from PIL import Image

from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import train_lesion as study


def photo(level):
    b = BytesIO()
    Image.new("RGB", (512, 512), (level, level, level)).save(b, format="PNG")
    return b.getvalue()


def test_tile_checkpoint_keys_on_photo_order(tmp_path, monkeypatch):
    monkeypatch.setattr(regions, "CACHE", tmp_path)
    photos = [photo(80), photo(100)]
    with ThreadPoolExecutor(1) as pool:

        def read(rows):
            return [k for k, _, _ in regions.extract_batch("train", 0, rows, pool)]

        first = read(photos)
        assert first[0] != first[1] and read(photos) == first
        assert read(photos[::-1]) == first[::-1]
        path = next(tmp_path.glob("*.pt"))
        record = torch.load(path, weights_only=True)
        record["tiles"][0] = 0
        torch.save(record, path)
        with pytest.raises(ValueError, match="Damaged"):
            read(photos[::-1])


def test_fit_checkpoint_invalidation(tmp_path, monkeypatch):
    monkeypatch.setattr(regions, "CACHE", tmp_path)
    calls = []

    def fit(*args):
        calls.append(1)
        return torch.ones(2, 2), torch.nn.Linear(1, 1)

    monkeypatch.setattr(study.mil, "crossfit", fit)
    flags = torch.zeros(2, 2, dtype=torch.bool)

    def run():
        return study.fit_seed(None, None, flags, "mean512", 10, {"data": "test"})

    _, first = run()
    _, second = run()
    assert len(calls) == 1
    torch.testing.assert_close(first, second)
    flags[0, 0] = True
    run()
    assert len(calls) == 2
