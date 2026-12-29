import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import hierarchy_transitions as audit


def test_joint_correctness_is_against_patient_truth():
    y = np.array([[0, 3], [3, 4], [2, 1], [1, 0]])
    eyes = np.array([[0, 3], [0, 2], [1, 0], [1, 3]])
    patient = np.array([3, 4, 4, 3])
    before = audit.state(y, eyes, patient)
    assert before.tolist() == [0, 1, 2, 3]
    after = np.array([1, 0, 3, 0])
    counts = audit.matrix(before, after)
    assert counts.sum() == 4
    result = audit.outcomes(counts)
    assert result["resolved_correct"] == result["resolved_wrong"] == 1
    assert result["new_conflicts"] == 1
    assert result["both_wrong_to_both_correct"] == 1
    with pytest.raises(ValueError):
        audit.matrix(before, after[:3])
