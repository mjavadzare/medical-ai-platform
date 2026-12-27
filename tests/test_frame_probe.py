import numpy as np
import pandas as pd
import pytest

from modules.diabetic_retinopathy.evaluation import frame_probe as probe
from modules.diabetic_retinopathy.preprocessing.prepare_data import METADATA


def test_training_rows_and_legacy_guard():
    manifest = pd.read_csv(METADATA)
    train, fingerprint = probe.training_rows(manifest)
    assert len(train) == 2229
    assert train.role.eq("primary").all() and train.split.eq("train").all()
    assert not train.label_conflict.any() and train.group_id.is_unique
    subset, same = probe.training_rows(manifest, legacy_holdout=True)
    assert same == fingerprint and len(subset) == 442
    assert set(subset.id_code) <= set(train.id_code)
    assert (
        manifest[manifest.group_id.isin(subset.group_id)].legacy_split.eq("test").all()
    )
    with pytest.raises(ValueError, match="Grouped v2"):
        probe.training_rows(manifest.drop(columns="role"))


def test_outline_ignores_texture_holes_and_isolated_noise():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[4:26, 7:27, 0] = 40
    box, mask = probe.silhouette(image, 25)
    assert box == (7, 4, 20, 22)
    assert mask.sum() == 440
    image[9:18, 9:18] = 0
    image[0, 0] = 255
    image[:, :, 1:] = 200
    np.testing.assert_array_equal(mask, probe.silhouette(image, 25)[1])
    with pytest.raises(ValueError, match="field"):
        probe.silhouette(np.zeros_like(image), 25)


def test_probe_deterministic_and_uses_held_out_scores(monkeypatch):
    y = np.array([0, 1] * 20)
    x = y[:, None]
    monkeypatch.setattr(probe, "FOREST", {**probe.FOREST, "n_estimators": 8})
    scores, report = probe.out_of_fold(x, y)
    assert report["fold_auroc"] == [1.0] * 5
    assert probe.bootstrap_interval(y, scores, draws=20) == [1.0, 1.0]
    assert probe.out_of_fold(np.ones_like(x), y)[1]["fold_auroc"] == [0.5] * 5
    np.testing.assert_array_equal(probe.out_of_fold(x, y)[0], scores)
    with pytest.raises(ValueError, match="per class"):
        probe.out_of_fold(x[:8], y[:8])
