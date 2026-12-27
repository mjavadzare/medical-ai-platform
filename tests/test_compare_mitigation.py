import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from modules.diabetic_retinopathy.evaluation import compare_mitigation as audit


def test_paired_bootstrap_matches_direct_metrics_with_ties_and_repeats():
    y = np.arange(5).repeat(4)
    base = np.eye(5)[np.roll(y, 2)]
    eligible = np.arange(len(y)) % 3 != 0
    modified = base.copy()
    modified[eligible] = 0.2
    views = {"original": base, "gray_96": modified, "scale": base}
    idx = audit.stratified_indices(y, draws=5)
    draws = audit.bootstrap(y, views, eligible, idx)
    for i, rows in enumerate(idx):
        assert np.all(np.bincount(y[rows]) == 4)
        probs = base[rows]
        assert draws["macro_f1"][i] == pytest.approx(
            f1_score(y[rows], probs.argmax(1), average="macro")
        )
        assert draws["auroc"][i] == pytest.approx(
            roc_auc_score(y[rows] >= 2, probs[:, 2:].sum(1))
        )
        expected = np.abs(probs[:, 2:].sum(1) - 0.6)[eligible[rows]].mean()
        assert draws["primary"][i] == pytest.approx(expected / 2)
    assert audit.paired_intervals(draws, draws)["primary"] == [0.0, 0.0]


def test_background_control_and_denominators():
    y = np.arange(5)
    base = np.eye(5)
    views = {k: base.copy() for k in audit.VIEWS["val"]}
    eligible = y > 0
    views["gray_96"][1] = base[2]
    data = audit.evaluate(y, views, eligible)
    assert data["gray_96"]["n"] == 4
    assert data["gray_96"]["flag_off_to_on"] == 1
    assert data["scale"]["n"] == 5
    views["gray_32"][0] = base[2]
    with pytest.raises(ValueError, match="control"):
        audit.evaluate(y, views, eligible)


def test_selection_requires_both_improvements_and_clean_performance():
    base = {"macro_f1": 0.6, "auroc": 0.93, "gray_96": 0.02, "scale": 0.1}
    better = {**base, "gray_96": 0.01, "scale": 0.09}
    assert audit.qualifies(better, base)
    for metric in ("gray_96", "scale"):
        assert not audit.qualifies({**better, metric: base[metric]}, base)
    for metric in ("macro_f1", "auroc"):
        assert not audit.qualifies({**better, metric: base[metric] - 0.011}, base)
