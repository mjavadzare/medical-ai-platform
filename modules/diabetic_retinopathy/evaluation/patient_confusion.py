"""Post hoc check of predicted grades under transfer. No fitting or model selection."""

from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_patient_external as study
from modules.diabetic_retinopathy.training.train_grl import save_result


def compare(raw, y, fields, expected):
    matrices = defaultdict(list)
    rows, _ = study.frozen.evaluate(raw, y, fields, matrices=matrices)
    if study.prior.base.summarize(rows) != expected:
        raise ValueError("Different patient results")
    return {name: np.mean(block, axis=0).tolist() for name, block in matrices.items()}


def evaluate():
    root = study.cohort.OUTPUT
    old = study.oof.study.read(study.prior.study.OUTPUT / "comparison.json")
    external = study.oof.study.read(root / "comparison.json")
    _, raw, y = study.data.validation()
    results = {"deepdrid": compare(raw, y, 2, old["means"])}
    entry = study.cohort.load("eyepacs")
    for site in ("eyepacs", "eyepacs_strict"):
        if site in external["cohorts"]:
            mask = (
                entry["strict"]
                if site.endswith("_strict")
                else torch.ones_like(entry["strict"])
            )
            raw, y = study.subset(entry, 1, mask)
            results[site] = compare(raw, y, 1, external["cohorts"][site]["means"])
    save_result("confusion.json", results, directory=root)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
