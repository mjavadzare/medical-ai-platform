"""Post hoc workload sensitivity for policies on the same soft student."""

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_defer as trial
from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import ood
from modules.diabetic_retinopathy.training import defer, distill
from modules.diabetic_retinopathy.training import defer_folds as folds
from modules.diabetic_retinopathy.training.train_grl import save_result

METHODS = ("soft", "gain_5", "direct_cost", "student_cost")
BUDGETS = tuple(range(0, 101, 5))


def curve(score, student, teacher):
    """Cost from replacing highest-score student predictions one at a time."""
    if (
        score.ndim != 1
        or score.shape != student.shape
        or score.shape != teacher.shape
        or not len(score)
        or not np.isfinite([score, student, teacher]).all()
    ):
        raise ValueError("Expected finite matched routing inputs")
    n = len(score)
    order = np.argsort(score, kind="stable")
    delta = np.r_[0, np.cumsum((student - teacher)[order])]
    keep = n * (100 - np.array(BUDGETS)) // 100
    return (teacher.sum() + delta[keep]) / n


@torch.no_grad()
def evaluate():
    audit, heads, _, big, small, grades = study.study()
    record = study.read(folds.OUTPUT / "comparison.json")
    routers = study.read(folds.OUTPUT / "routers.json")
    if audit != record["cohort"] or routers["folds"]["students"] != record["students"]:
        raise ValueError("Changed inputs")
    report = {"nominal_deferred_percent": list(BUDGETS), "sites": {}}
    for site, y in grades.items():
        if site == "cal":
            continue
        z = torch.stack([h(big[site]) for h in heads])
        teacher = ood.prediction(z.double().numpy())[0].argmax(1)
        fallback = defer.cost(*defer.outcomes(y, teacher))
        costs = {m: [] for m in METHODS}
        pairs = []
        for seed in distill.SEEDS:
            model, mean, scale = distill.restore("soft", seed, audit["split"])
            logits = model((small[site] - mean) / scale)[0]
            p, s = ood.prediction(logits.double().numpy()[None])
            scores = defer.scores(p, routers["runs"][str(seed)]["models"])
            scores["soft"] = s["confidence"]
            student = defer.cost(*defer.outcomes(y, p.argmax(1)))
            for m in METHODS:
                costs[m].append(curve(scores[m], student, fallback))
            pairs.append((scores["direct_cost"], scores["gain_5"], student - fallback))
        means = {m: np.mean(block, axis=0).tolist() for m, block in costs.items()}
        for m, values in means.items():
            np.testing.assert_allclose(
                values[BUDGETS.index(20)], record["means"]["matched"][site][m]["cost_5"]
            )
        report["sites"][site] = {
            "cost_5": means,
            "direct_minus_gain_at_20": trial.paired(
                *[np.stack(v) for v in zip(*pairs, strict=True)]
            ),
        }
    save_result("capacity.json", report, directory=folds.OUTPUT)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
