import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation.frame_sensitivity import (
    FILLS,
    OUTLINE_COLOR,
    exterior,
    paired_metrics,
    summarize,
    variants,
    verify_weights,
)


def test_refuse_weights_without_holdout_provenance():
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        verify_weights(__file__)


def test_intervention_only_touches_guarded_edge_connected_background():
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[23:73, 23:73] = (90, 55, 35)
    image[36:60, 36:60] = 0  # dark hole inside field
    image[:, 10, 1] = 130  # stray green light also gets a safety margin
    image[2, 85] = 6
    original = image.copy()
    mask = exterior(image)
    assert mask[0, 0] and mask[0, -1]
    assert not mask[2, 85]
    assert not mask[18:78, 18:78].any()
    assert not mask[:, 5:16].any()
    samples, fraction = variants(image)
    assert 0 < fraction < 1
    for fill in FILLS:
        result = samples[f"gray_{fill}"]
        assert np.all(result[mask] == fill)
        np.testing.assert_array_equal(result[~mask], original[~mask])
    np.testing.assert_array_equal(image, original)
    outline = samples["outline_only"]
    assert (outline[48, 48] == OUTLINE_COLOR).all()
    assert not outline[0, 0].any()


def test_summed_probability_and_argmax_flag_are_distinct():
    # First row sums to 0.60 for grades >=2 but argmax is grade 1.
    base = np.array([[0.05, 0.35, 0.21, 0.19, 0.20], [0, 0, 1, 0, 0], [1, 0, 0, 0, 0]])
    other = np.array([[0.05, 0.35, 0.40, 0.1, 0.1], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
    result = paired_metrics(base, other)
    assert result["grade_flips"] == 3
    assert result["flag_off_to_on"] == result["flag_on_to_off"] == 1
    assert result["abs_delta_ge_10pp"] == 1
    assert result["mean_abs_delta_p_ge2"] == pytest.approx(1 / 3, abs=1e-6)
    assert paired_metrics(base, base)["mean_total_variation"] == 0


def test_unchanged_controls_and_denominators():
    base = np.eye(5)
    edited = base.copy()
    edited[0] = base[3]
    predictions = {
        "original": base,
        "outline_only": base,
        **{f"gray_{v}": edited for v in FILLS},
    }
    area = np.array([0.2, 0, 0, 0, 0])
    result = summarize(predictions, area, np.arange(5))
    intervention = result["interventions"]["gray_32"]
    assert intervention["eligible"]["n"] == 1
    assert intervention["all"]["n"] == 5
    assert intervention["all"]["grade_flips"] == 1
    with pytest.raises(ValueError, match="Negative control"):
        summarize(predictions, area[::-1], np.arange(5))
    with pytest.raises(ValueError, match="No eligible"):
        summarize(predictions, np.zeros(5), np.arange(5))
