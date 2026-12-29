"""Learn the value of calling a fallible teacher using only student scores."""

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import ood, selective
from modules.diabetic_retinopathy.training import defer_folds as folds
from modules.diabetic_retinopathy.training import distill, oof
from modules.diabetic_retinopathy.training.train_grl import save_result

WEIGHTS = (2, 5, 10)
PRIMARY = 5


def outcomes(y, pred):
    if (
        y.ndim != 1
        or pred.shape != y.shape
        or not np.isin(y, range(5)).all()
        or not np.isin(pred, range(5)).all()
    ):
        raise ValueError("Invalid grades")
    return pred != y, (pred < 3) & (y >= 3)


def cost(error, undercall, weight=PRIMARY):
    return error + (weight - 1) * undercall


def features(p):
    _, stats = selective.features(p[None])
    return np.column_stack((p, np.eye(5)[p.argmax(1)], stats[:, :3], p[:, 3:].sum(1)))


def fit(p, y, teacher):
    x = features(p)
    pred = p.argmax(1)
    wrong, missed = outcomes(y, pred)
    other, other_missed = outcomes(y, teacher)
    low = pred < 3
    return {
        "student_error": selective.fit_error(x, wrong, 1),
        "student_miss": selective.fit_error(x[low], missed[low], 1),
        "teacher_error": selective.fit_error(x, other, 1),
        "teacher_miss": selective.fit_error(x, other_missed, 1),
    }


def scores(p, models):
    x = features(p)

    def probability(name):
        model = models[name]
        return expit(x @ np.asarray(model["weights"]) + model["intercept"])

    low = p.argmax(1) < 3
    err = probability("student_error")
    miss = probability("student_miss") * low
    other = probability("teacher_error")
    other_miss = probability("teacher_miss")
    return {
        "direct_cost": cost(1 - p.max(1), p[:, 3:].sum(1) * low),
        "student_error": err,
        "student_cost": cost(err, miss),
        "error_gain": err - other,
        **{
            f"gain_{w}": cost(err, miss, w) - cost(other, other_miss, w)
            for w in WEIGHTS
        },
    }


def train():
    torch.set_num_threads(1)
    audit, _, _, y, *_ = oof.inputs()
    held = oof.restore(audit)
    students = folds.restore(audit, held)
    teacher = ood.prediction(held.double().numpy())[0].argmax(1)
    labels = y.numpy()
    report = {"folds": oof.study.read(folds.OUTPUT / "folds.json"), "runs": {}}
    with threadpool_limits(limits=1, user_api="blas"):
        for seed, logits in zip(distill.SEEDS, students, strict=True):
            p = ood.prediction(logits.double().numpy()[None])[0]
            models = fit(p, labels, teacher)
            student = p.argmax(1)
            report["runs"][str(seed)] = {
                "models": models,
                "errors_and_misses": {
                    name: [int(x.sum()) for x in outcomes(labels, pred)]
                    for name, pred in (("student", student), ("teacher", teacher))
                },
            }
    save_result("routers.json", report, directory=folds.OUTPUT)
    if report != oof.study.read(folds.OUTPUT / "routers.json"):
        raise ValueError("Router round trip failed")
    print("Fitted routers", list(report["runs"]))


if __name__ == "__main__":
    train()
