import pytest
import torch

from modules.diabetic_retinopathy.evaluation import patient_frozen as study


def test_lock_and_changed_records(monkeypatch):
    for key in study.LOCK:
        assert study.checked(key)
    key = "disagreement/routers.json"
    monkeypatch.setitem(study.LOCK, key, "changed")
    with pytest.raises(ValueError):
        study.checked(key)


def test_single_field_is_unit_attention():
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = study.mv.Grader(7, "joint").eval()
        x = torch.randn(6, 7)
        eye = model.trunk(x).reshape(3, 2, -1)
        one = model.patient(torch.cat([eye.mean(1), eye.amax(1)], dim=-1))
        expanded = study.expand(x, 1)
        e, p = model(expanded.reshape(3, 2, 2, 7))
        torch.testing.assert_close(e, model.eye(eye))
        torch.testing.assert_close(p, one)
        assert study.expand(expanded, 2) is expanded
        with pytest.raises(ValueError):
            study.expand(x, 2)
