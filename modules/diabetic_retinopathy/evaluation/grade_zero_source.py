"""Choose a guarded grade-zero threshold on existing nested source predictions."""

import json

import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as prev
from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import patient_frozen
from modules.diabetic_retinopathy.training import dro_defer as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer_oof as source
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = study.OUTPUT.parent / "grade_zero"
REFERENCE = "constrained"


def setup():
    trained = oof.study.read(source.OUTPUT / "routers.json")
    frozen = oof.study.read(study.OUTPUT / "policies.json")
    if (
        frozen["config"] != study.CONFIG
        or frozen["prior_sha256"] != study.fingerprint()
        or trained["source"] != oof.study.read(source.OUTPUT / "crossfit.json")
    ):
        raise ValueError("Changed router inputs")
    return (
        json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"],
        trained["students"][prev.PRIMARY],
        frozen["policies"][prev.PRIMARY],
    )


def score(a, seed, *args):
    return dict(prev.referral_queues(a, seed, *args))[20][REFERENCE]


def choose():
    args = setup()
    _, grades, predictions = source.load()
    rows = []
    for j, seed in enumerate(mv.SEEDS):
        for f in range(2):
            a, b = [predictions[arm][j, :, f] for arm in (prev.PRIMARY, "dino")]
            queue = score((a[:, :2], a[:, 2]), seed, *args)
            rows.append(
                gz.sweep(
                    grades.max(1), a[:, 2], b[:, 2], gz.risk.refer(queue, 20), True
                )
            )
    report = {
        "prior": study.fingerprint(),
        "patients": len(grades),
        "seeds": list(mv.SEEDS),
        "simulations": len(rows),
        "margin": gz.LIMIT,
        **gz.select(rows),
    }
    save_result("threshold.json", report, directory=OUTPUT)
    print("Selected factor", report["factor"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        choose()
