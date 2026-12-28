import hashlib

import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.fit_conformal import lock, verify_groups
from modules.diabetic_retinopathy.evaluation.fit_selective import learn, split


def test_source_identity():
    y = np.repeat(np.arange(5), 10)
    groups = np.array([str(i) for i in range(50)])
    idx = split(y, groups)
    spec = {
        k: {
            "sha256": hashlib.sha256("\n".join(groups[ix]).encode()).hexdigest(),
            "grades": [5] * 5,
        }
        for k, ix in zip(("fit", "calibration"), idx, strict=True)
    }
    verify_groups(y, groups, spec)
    with pytest.raises(ValueError):
        verify_groups(y, groups[::-1], spec)


def test_threshold_grid_fixed_before_calibration():
    rng = np.random.default_rng(10)
    fit, cal, changed = rng.dirichlet(np.ones(5), size=(3, 5, 100))
    y = np.arange(100) % 5
    old = learn([fit], y, [cal])
    first = lock(fit, cal, y, old)
    second = lock(fit, changed, y, old)
    assert first["sets"] != second["sets"]
    for name, record in first["risk"].items():
        assert [r["cut"] for r in record["grid"]] == [
            r["cut"] for r in second["risk"][name]["grid"]
        ]
    for method in first["calibration_sets"].values():
        for level, result in method.items():
            assert result["hits"] >= int(level)
