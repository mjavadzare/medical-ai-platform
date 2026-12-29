"""Verify the locked patient heads and routers before any external predictions."""

import csv
import hashlib
import json
from collections import defaultdict
from io import StringIO

import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_disagreement as prior
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data

LOCK = {
    "disagreement/routers.json": "5ae68fdca68ce5a8d2880f1e69723a3ea2eac91f8d6000857294f6b2ca878c9c",
    "multiview/training.json": "708316e29ec96092d4a9b59eb9567e10832debfb59b511d8b8f59ada287514e9",
    "disagreement/runs.csv": "36689db07cecd4e74e8b220485a74b9e3d4476e829ac8b1fcb746360cb83a452",
}


def checked(name):
    text = (data.OUTPUT.parent / name).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != LOCK[name]:
        raise ValueError("Changed frozen record")
    return text


def expand(x, fields):
    if fields not in (1, 2) or x.ndim != 2 or len(x) % (2 * fields):
        raise ValueError("Expected complete bilateral fields")
    return x.repeat_interleave(2, dim=0) if fields == 1 else x


@torch.no_grad()
def evaluate(raw, grades, fields, *, matrices=None):
    record = json.loads(checked("multiview/training.json"))
    trained = json.loads(checked("disagreement/routers.json"))
    if (
        record["config"] != mv.CONFIG
        or trained["crossfit"]["key"]["audit"] != record["audit"]
    ):
        raise ValueError("Mismatched joint training")
    inputs = {name: expand(raw[name], fields) for name in data.ENCODERS}
    if any(len(x) != 4 * len(grades) for x in inputs.values()):
        raise ValueError("Mismatched patients")
    rows, samples = [], defaultdict(list)
    for seed in mv.SEEDS:
        a, b = [
            prior.base.predict(inputs, record["audit"], record, name, "joint", seed)
            for name in data.ENCODERS
        ]
        models = trained["runs"][str(seed)]["models"]
        rows.extend(
            prior.evaluate_seed(
                grades.numpy(), a, b, models, seed, samples, matrices=matrices
            )
        )
    return rows, samples


def replay():
    _, raw, grades = data.validation()
    rows, _ = evaluate(raw, grades, 2)
    expected = csv.DictReader(StringIO(checked("disagreement/runs.csv")))
    for row, old in zip(rows, expected, strict=True):
        if row != {k: v if k == "method" else float(v) for k, v in old.items()}:
            raise ValueError("Changed historical outcomes")
    return len(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        print("Replayed", replay())
