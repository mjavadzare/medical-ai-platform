"""Post hoc capacity-matched diagnostic using retrospective score ranks."""

import csv

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_distill as bench
from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import ood
from modules.diabetic_retinopathy.training import distill


def accept(scores):
    if not np.isfinite(scores).all() or scores.ndim != 1 or len(scores) < 2:
        raise ValueError("Invalid scores")
    keep = np.zeros(len(scores), dtype=bool)
    keep[np.argsort(scores, kind="stable")[: len(scores) * 4 // 5]] = True
    return keep


def metrics(y, p, s, teacher):
    keep = accept(s)
    pred = p.argmax(1)
    return {
        "retained": int(keep.sum()),
        "errors": int((keep & (pred != y)).sum()),
        "severe_misses": int((keep & (pred < 3) & (y >= 3)).sum()),
        "agreement": float(np.mean(keep == accept(teacher))),
    }


@torch.no_grad()
def rows():
    audit, heads, _, big, small, grades = study.study()
    if audit != study.read(bench.OUTPUT / "comparison.json")["audit"]:
        raise ValueError("Mismatched inputs")
    for site, y in grades.items():
        if site == "cal":
            continue
        logits = torch.stack([h(big[site]) for h in heads])
        p, s = ood.prediction(logits.double().numpy())
        ref = s["confidence"]
        yield dict(site=site, method="teacher", seed=None, **metrics(y, p, ref, ref))
        for seed in distill.SEEDS:
            for arm in distill.ARMS:
                model, mu, scale = distill.restore(arm, seed, audit["split"])
                z, r, _ = model((small[site] - mu) / scale)
                p, s = ood.prediction(z.double().numpy()[None])
                scores = {arm: s["confidence"]}
                if arm == "uncertainty":
                    scores[arm + "_confidence"] = scores[arm]
                    scores[arm] = r.numpy()
                for method, score in scores.items():
                    yield dict(
                        site=site, method=method, seed=seed, **metrics(y, p, score, ref)
                    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = list(rows())
    with (bench.OUTPUT / "matched80.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
