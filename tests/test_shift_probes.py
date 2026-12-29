import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import shift_probes as study


def test_grade_zero_probe_report():
    root = study.frames.OUTPUT
    report = study.cohort.oof.study.read(root / "probes.json")
    counts = study.cohort.oof.study.read(root / "comparison.json")["cohorts"]
    for name, q in report["quartiles"].items():
        assert q["patients"] == counts[name]["sample"]["patient_grades"][0]
        for metric in ("area", "brightness", "contrast"):
            assert len(q[metric]) == 3 and q[metric] == sorted(q[metric])
    for group in report["probes"].values():
        assert set(group) == {"field1", "field2"}
        for models in group.values():
            assert set(models) == {
                *study.data.ENCODERS,
                "outline",
                "intensity",
                "frame_and_intensity",
            }
            for pair in models.values():
                for key in ("site", "shuffled"):
                    v = pair[key]
                    assert len(v["folds"]) == 5 and all(0 <= s <= 1 for s in v["folds"])
                    assert v["mean"] == pytest.approx(np.mean(v["folds"]))


def test_true_zero_only_and_symmetric_eye_averaging():
    images = np.broadcast_to(np.arange(16).reshape(4, 2, 2, 1), (4, 2, 2, 66))
    raw = {
        name: torch.arange(16, dtype=torch.float32)[:, None]
        for name in study.data.ENCODERS
    }
    grades = torch.tensor([[0, 0], [0, 1], [1, 0], [0, 0]])
    mask = np.ones(4, dtype=bool)
    x, stats = study.features(raw, grades, images, 1, mask)
    assert stats["patients"] == 2
    for a in x.values():
        np.testing.assert_allclose(a[:, 0], [2, 14])
    mask[-1] = False
    assert study.features(raw, grades, images, 0, mask)[1]["patients"] == 1
    with pytest.raises(ValueError):
        study.features(raw, grades, images, 2, mask)


def test_probe_separates_distinct_constant_sites():
    a = np.zeros((30, 2))
    b = np.ones((80, 2))
    scores = study.compare({"test": a}, {"test": b})["test"]
    assert scores["site"]["folds"] == [1.0] * 5
    assert scores["shuffled"]["mean"] < 0.9
    with pytest.raises(ValueError):
        study.compare({"test": a[:4]}, {"test": b})
