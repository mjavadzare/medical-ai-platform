"""Post hoc unit-of-referral ablation using fixed, paired field probabilities."""

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_multiview as study
from modules.diabetic_retinopathy.evaluation import compare_ood, ood
from modules.diabetic_retinopathy.evaluation import matched_referral as matched
from modules.diabetic_retinopathy.training import distill
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result

UNITS = {"image": 1, "eye": 2, "patient": 4}


def replace(student, teacher, rule, unit):
    """Canonical order is patient, then side, then field."""
    if (
        student.shape != teacher.shape
        or student.ndim != 2
        or student.shape[1] != 5
        or len(student) % 20
        or rule not in ("confidence", "direct")
    ):
        raise ValueError("Expected complete groups and identical view budget")
    size = UNITS[unit]
    score = 1 - student.max(1)
    if rule == "direct":
        score += 4 * (student.argmax(1) < 3) * student[:, 3:].sum(1)
    priority = score.reshape(-1, size).max(1)
    use = np.repeat(~matched.accept(priority), size)
    return study.pooled(np.where(use[:, None], teacher, student)), use


def models(raw, audit, record):
    split, heads, *_ = compare_ood.source()
    teacher = ood.prediction(
        torch.stack([h(raw["dinov3"]) for h in heads]).double().numpy()
    )[0]
    for seed in distill.SEEDS:
        net, mu, scale = distill.restore("soft", seed, split)
        logits = net((raw["convnextv2"] - mu) / scale)[0]
        yield (
            "prior",
            seed,
            ood.prediction(logits.double().numpy()[None])[0],
            teacher,
        )
        student, expert = [
            study.predict(raw, audit, record, name, "view", seed)[0].reshape(-1, 5)
            for name in data.ENCODERS
        ]
        yield "local", seed, student, expert


@torch.no_grad()
def evaluate():
    _, raw, y = data.validation()
    audit = compare_ood.read(data.OUTPUT / "audit.json")
    record = compare_ood.read(data.OUTPUT / "training.json")
    reference = compare_ood.read(data.OUTPUT / "comparison.json")["means"]
    rows = []
    for source, seed, student, teacher in models(raw, audit, record):
        for rule in ("confidence", "direct"):
            for unit in UNITS:
                eyes, use = replace(student, teacher, rule, unit)
                row, _ = study.metrics.evaluate(y.numpy(), eyes)
                row.update(
                    seed=seed,
                    method=f"{source}_{rule}_{unit}",
                    dino_views=int(use.sum()),
                    dino_patients=int(use.reshape(-1, 4).any(1).sum()),
                )
                rows.append(row)
    means = study.summarize(rows)
    for rule, prior in (("confidence", "prior_soft"), ("direct", "prior_direct_cost")):
        if means[f"prior_{rule}_image"] != reference[prior]:
            raise ValueError("Changed image policy")
    save_result(
        "referral_unit.json", {"means": means, "runs": rows}, directory=data.OUTPUT
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    evaluate()
