"""Post hoc paired transitions at the severe grade boundary."""

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_hierarchy as trial
from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.evaluation.matched_referral import accept
from modules.diabetic_retinopathy.training import hierarchy as h
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_hierarchy as training
from modules.diabetic_retinopathy.training.train_grl import save_result

STATES = ("both_correct", "patient_only_correct", "eyes_only_correct", "both_wrong")


def state(y, eyes, patient):
    truth = y.max(1) >= 3
    return 2 * ((patient >= 3) != truth) + ((eyes.max(1) >= 3) != truth)


def matrix(before, after):
    if (
        before.shape != after.shape
        or before.ndim != 1
        or not np.isin([before, after], range(4)).all()
    ):
        raise ValueError("Unmatched decisions")
    return np.bincount(before * 4 + after, minlength=16).reshape(4, 4)


def outcomes(table):
    return {
        "resolved_correct": float(table[1:3, 0].sum()),
        "resolved_wrong": float(table[1:3, 3].sum()),
        "new_conflicts": float(table[[0, 3], 1:3].sum()),
        "remaining_conflicts": float(table[1:3, 1:3].sum()),
        "both_correct_to_both_wrong": float(table[0, 3]),
        "both_wrong_to_both_correct": float(table[3, 0]),
    }


@torch.no_grad()
def evaluate():
    ref, raw, y = data.validation()
    y = y.numpy()
    audit = oof.study.read(data.OUTPUT / "audit.json")
    prior = oof.study.read(data.OUTPUT / "training.json")
    record = oof.study.read(training.OUTPUT / "training.json")
    means = oof.study.read(training.OUTPUT / "comparison.json")["means"]
    if audit != record["audit"] or audit["key"]["validation_sha256"] != ref["sha256"]:
        raise ValueError("Changed data")
    runs = {}
    for seed in mv.SEEDS:
        old = [
            trial.base.predict(raw, audit, prior, k, "joint", seed)
            for k in data.ENCODERS
        ]
        new = [trial.predict(raw, record, k, h.PRIMARY, seed) for k in data.ENCODERS]
        keep = accept(hm.priority(old[0][1], "direct"))
        current = accept(hm.priority(new[0][1], "direct"))
        baseline = state(y, *trial.route(*old, keep, "raw"))
        for name, models, mask, decoder in (
            (h.PRIMARY + "_direct", new, current, "raw"),
            (h.PRIMARY + "_fixed", new, keep, "raw"),
            ("original_max", old, keep, "max"),
            ("original_map", old, keep, "map"),
            (h.PRIMARY + "_map", new, current, "map"),
        ):
            after = state(y, *trial.route(*models, mask, decoder))
            runs.setdefault(name, []).append(matrix(baseline, after))
    result = {}
    for name, tables in runs.items():
        table = np.mean(tables, axis=0)
        for policy, totals in [("original_direct", table.sum(1)), (name, table.sum(0))]:
            row = means[policy]
            np.testing.assert_allclose(
                [totals[1] + totals[2], totals[1], totals[3]],
                [
                    row["boundary_disagreement"],
                    row["boundary_patient_correct"],
                    row["both_wrong_boundary"],
                ],
            )
        result[name] = {
            "counts": table.tolist(),
            "per_seed": np.stack(tables).tolist(),
            **outcomes(table),
        }
    save_result(
        "transitions.json",
        {"order": STATES, "seeds": mv.SEEDS, "from": "original_direct", "to": result},
        directory=training.OUTPUT,
    )
    print(outcomes(np.array(result[h.PRIMARY + "_direct"]["counts"])))


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
