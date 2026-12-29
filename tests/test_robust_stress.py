import pytest
import torch

from modules.diabetic_retinopathy.evaluation import robust_stress as study


def test_stress_hash_rejects_reordered_views():
    raw = {
        name: torch.arange(4 * cfg["width"]).reshape(4, -1).float()
        for name, cfg in study.ood_data.ff.MODELS.items()
        if name in study.data.ENCODERS
    }
    expected = {k: study.oof.digest(v) for k, v in raw.items()}
    study.verify(raw, expected, 4)
    first = study.data.ENCODERS[0]
    raw[first] = raw[first].flip(0)
    with pytest.raises(ValueError):
        study.verify(raw, expected, 4)
