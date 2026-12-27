import pandas as pd
import pytest
import torch

from modules.diabetic_retinopathy.training import foundation_features as ff


@pytest.mark.parametrize("prefix", [1, 5])
def test_exclude_registers(prefix):
    x = torch.arange(16).reshape(2, 8, 1).float()
    cls, mean = ff.read_tokens(x, prefix).chunk(2, 1)
    torch.testing.assert_close(cls, x[:, 0])
    torch.testing.assert_close(mean, x[:, prefix:].mean(1))
    with pytest.raises(ValueError):
        ff.read_tokens(x[:, :prefix], prefix)


def test_encoder_cache_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(ff, "CACHE", tmp_path)
    rows = pd.DataFrame({"id_code": ["a", "b"], "role": "primary", "split": "train"})
    args = (rows, "train", "original", "manifest")
    key = ff.feature_key("dinov3", *args)
    data = {"key": key, "x": torch.zeros(2, 768)}
    path = tmp_path / "dinov3_train_original.pt"
    torch.save(data, path)
    assert ff.load_features("dinov3", *args)["key"] == key
    with pytest.raises(ValueError, match="Stale"):
        ff.load_features("dinov3", rows.iloc[::-1], *args[1:])
    for change in ({"weights": "other"}, {"prefix": 1}, {"timm": "old"}):
        torch.save({**data, "key": {**key, **change}}, path)
        with pytest.raises(ValueError, match="Stale"):
            ff.load_features("dinov3", *args)
    with pytest.raises(ValueError):
        ff.feature_key("dinov3", rows.assign(split="test"), *args[1:])
