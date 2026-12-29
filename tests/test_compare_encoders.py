import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation import compare_encoders as comp


def test_schedules_preserve_encoder_and_seed():
    heads = {
        (arm, seed, name): (arm, seed, name)
        for arm in comp.study.CYCLES
        for seed in comp.mv.SEEDS
        for name in comp.data.ENCODERS
    }
    mapped = comp.combine(heads)
    assert len(mapped) == 40
    for (arm, seed, name), (schedule, s, n) in mapped.items():
        assert (s, n) == (seed, name)
        frame = (
            arm == "both_frame"
            or arm == "specific"
            and name == "convnextv2"
            or arm == "swapped"
            and name == "dinov3"
        )
        assert schedule == ("frame" if frame else "filter")


def test_patient_grade_and_referral_are_independent_of_eye_order():
    torch.manual_seed(0)
    model = comp.mv.Grader(6, "joint")
    x = torch.randn(11, 2, 2, 6)

    def features(z):
        e, p = [v.detach().double().softmax(-1).numpy() for v in model(z)]
        return comp.patient_frozen.prior.dr.features(e, p)

    a, b = features(x), features(x.flip(1))
    for name in a:
        np.testing.assert_allclose(a[name], b[name], atol=1e-12)


def test_sparse_grade_strata_retain_grade_counts():
    rng = np.random.default_rng(42)
    y = np.array([0, 0, 2, 2, 3])
    strata = comp.robust_metrics.shift.strata
    with pytest.raises(ValueError):
        strata(y, rng, 6)
    for idx in strata(y, rng, 6, observed_only=True):
        assert np.array_equal(y[idx], y)
    with pytest.raises(ValueError):
        strata(np.array([0, 1, 6]), rng, 6, observed_only=True)
