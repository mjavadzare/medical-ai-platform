"""Validation-only grading error and grade 3–4 detection diagnostics."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from modules.diabetic_retinopathy.evaluation.compare_mitigation import PRIMARY

FOLDS = 5
FOLD_SEED = 10


def fold_ids(y):
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=FOLD_SEED)
    ids = np.empty(len(y), dtype=int)
    for i, (_, held) in enumerate(splitter.split(y, y)):
        ids[held] = i
    return ids


def cross_fit(positive, score, folds):
    """Predict on held rows using a cutoff fit only to other folds' negatives."""
    decisions = np.zeros(len(score), dtype=bool)
    for fold in np.unique(folds):
        held = folds == fold
        negatives = score[~held & ~positive]
        if not len(negatives):
            raise ValueError("Expected negatives outside each held fold")
        # Exclude the (budget + 1)th largest negative and all its ties.
        budget = len(negatives) // 20
        cutoff = np.partition(negatives, -budget - 1)[-budget - 1]
        decisions[held] = score[held] > cutoff
    return decisions


def severity_metrics(y, predictions, eligible, folds):
    base = predictions["original"]
    grade = base.argmax(1)
    positive = y >= 3
    score = base[:, 3:].sum(1)
    decisions = cross_fit(positive, score, folds)
    metrics = {
        "mae": float(np.abs(grade - y).mean()),
        "ap3": float(average_precision_score(positive, score)),
        "auroc3": float(roc_auc_score(positive, score)),
        "brier3": float(np.square(score - positive).mean()),
        "miss3": int((grade[positive] < 3).sum()),
        "miss3_to_lt2": int((grade[positive] < 2).sum()),
        "sensitivity3": float((grade[positive] >= 3).mean()),
        "specificity3": float((grade[~positive] < 3).mean()),
        "held_sensitivity3": float(decisions[positive].mean()),
        "held_specificity3": float((~decisions[~positive]).mean()),
    }
    for view in PRIMARY:
        shift = np.abs(predictions[view][:, 3:].sum(1) - score)
        if view == "gray_96":
            shift = shift[eligible]
        metrics[f"{view}_3"] = float(shift.mean())
    metrics["drift3"] = (metrics["gray_96_3"] + metrics["scale_3"]) / 2
    return metrics


def sampled_ap(positive, score, indices):
    """Noninterpolated AP. Count precision only after the last tie at each score."""
    ranked = np.argsort(-score[indices], axis=1)
    order = np.take_along_axis(indices, ranked, axis=1)
    cumulative = positive[order].cumsum(1)
    ends = np.empty_like(order, dtype=bool)
    ends[:, :-1] = score[order[:, :-1]] != score[order[:, 1:]]
    ends[:, -1] = True
    # Walk backwards to copy each tie block's final count and position.
    positions = np.arange(order.shape[1])
    final = np.minimum.accumulate(
        np.where(ends, positions, order.shape[1])[:, ::-1], axis=1
    )[:, ::-1]
    precision = np.take_along_axis(cumulative, final, axis=1) / (final + 1)
    return (positive[order] * precision).sum(1) / cumulative[:, -1]


def paired_draws(y, predictions, eligible, indices):
    """The same grade-by-width draws are used for both comparison arms."""
    base = predictions["original"]
    grade = base.argmax(1)
    pred, true = grade[indices], y[indices]
    output = {"mae": np.abs(pred - true).mean(1)}
    output["ap3"] = sampled_ap(y >= 3, base[:, 3:].sum(1), indices)
    f1 = np.zeros(len(indices))
    for k in range(5):
        actual, guessed = true == k, pred == k
        f1 += 2 * (actual & guessed).sum(1) / (actual.sum(1) + guessed.sum(1)) / 5
    output["macro_f1"] = f1
    for k, label in ((2, "primary"), (3, "drift3")):
        score = base[:, k:].sum(1)
        gray = np.abs(predictions["gray_96"][:, k:].sum(1) - score)
        scale = np.abs(predictions["scale"][:, k:].sum(1) - score)
        background = (gray * eligible)[indices].sum(1) / eligible[indices].sum(1)
        output[label] = (background + scale[indices].mean(1)) / 2
    return output
