import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_robust as trial


def test_stress_and_clean_control_checks():
    with pytest.raises(ValueError):
        trial.check(
            "both", {}, {"patient": []}, {"both": {"means": {}, "confusion": {}}}, {}
        )
    with pytest.raises(ValueError):
        trial.check(
            "shrink_field1",
            {"patient": 1},
            {},
            {},
            {"variants": {"shrink": {"field1": {}}}},
        )


def test_normalize_then_predict_without_mixing_patients():
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(42)
        model = trial.mv.Grader(8, "joint").eval()
        x = torch.randn(24, 8)
        mu, scale = torch.arange(8), torch.arange(1, 9)
        result = trial.predict(x, model, mu, scale)
        for i in range(6):
            expected = model(((x[4 * i : 4 * i + 4] - mu) / scale).reshape(1, 2, 2, 8))
            for value, logit in zip(result, expected, strict=True):
                np.testing.assert_allclose(
                    value[i], logit[0].double().softmax(-1).numpy(), atol=1e-6
                )
