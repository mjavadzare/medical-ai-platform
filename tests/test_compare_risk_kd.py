import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_risk_kd as r


@pytest.mark.parametrize(
    "upper,miss,passes",
    [(-0.001, 0.02, True), (0.0, 0.01, False), (-0.01, 0.021, False)],
)
def test_both_upper_endpoints_required(upper, miss, passes):
    result = r.decision(
        {
            "overcall_rate": {"ci95": [-0.1, upper]},
            "severe_miss_rate": {"ci95": [-0.1, miss]},
        }
    )
    assert result["passes"] is passes


def test_binary_calibration_and_rank_can_differ():
    p = np.array(
        [
            [0, 0, 0, 1, 0],
            [0.4, 0, 0, 0.3, 0.3],
            [0.39, 0, 0, 0.31, 0.3],
            [1, 0, 0, 0, 0],
        ]
    )
    y = np.array([3, 0, 3, 1])
    m = r.diagnostics(p, p, y)
    assert m["severe_brier"] == pytest.approx((0.6**2 + 0.39**2) / 4)
    assert m["severe_ece"] == pytest.approx((0.6 - 0.39) / 4)
    assert m["uncertainty_gap"] == 0


def test_reference_comparison_allows_only_extra_diagnostics():
    def example():
        return {
            "sample": 10,
            "budget": 2,
            "outcomes": {
                k: {"transfer": {"brier": 0.3}, "uniform_cost": 1.0} for k in r.CONTROLS
            },
        }

    old, new = example(), example()
    new["outcomes"]["combined"]["transfer"]["severe_brier"] = 0.2
    r.check_reference(new, old)
    new["outcomes"]["combined"]["transfer"]["brier"] = 0.4
    with pytest.raises(ValueError):
        r.check_reference(new, old)
