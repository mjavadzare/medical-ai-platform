import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_domain_failure as study


def test_view_selection_keeps_patient_and_side_order():
    x = torch.arange(24).reshape(12, 2)
    for a, b in study.VIEWS.values():
        ix = [start + offset for start in (0, 4, 8) for offset in (a, 2 + b)]
        assert torch.equal(study.select(x, (a, b)), x[ix])
    with pytest.raises(ValueError):
        study.select(x[:-1], (0, 1))
    with pytest.raises(ValueError):
        study.select(x, (1, 2))


def test_shared_errors_are_conditioned_on_grade_zero():
    a, b = np.zeros((2, 5, 8))
    a[:, study.stats.ERROR] = [1, 0, 1, 0, 1]
    b[:, study.stats.ERROR] = [1, 1, 0, 0, 1]
    parts = study.zero_errors(
        {"patient": [(None, a, b)] * 5}, np.array([0, 0, 0, 0, 3])
    )
    assert len(parts) == 4 and set(parts.values()) == {0.25}
