"""Evaluate locked single students against the restored teacher and controls."""

import csv
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import ood, ood_data
from modules.diabetic_retinopathy.training import distill
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = ood_data.OUTPUT.parent / "distillation"


@torch.no_grad()
def evaluate_student(arm, seed, digest, small, grades, teacher, distances):
    model, mean, scale = distill.restore(arm, seed, digest)
    probs, scores = {}, {}
    for site, x in small.items():
        if site == "train":
            continue
        logits, review, _ = model((x - mean) / scale)
        probs[site], scores[site] = ood.prediction(logits.double().numpy()[None])
        scores[site].update(distances[site])
        if arm == "uncertainty":
            scores[site]["transfer"] = review.numpy()

    def classify(key):
        return study.classification(
            grades, probs, {k: v[key] for k, v in scores.items()}, teacher
        )

    result = {"grading": classify("confidence"), "detection": ood.benchmark(scores)}
    if arm == "uncertainty":
        result["confidence_only"] = result["grading"]
        result["grading"] = classify("transfer")
    return result


def flatten(data):
    for seed, methods in data["runs"].items():
        for name, result in methods.items():
            for key in ("grading", "confidence_only"):
                if key not in result:
                    continue
                method = name if key == "grading" else "uncertainty_confidence"
                for site, row in result[key].items():
                    yield dict(method=method, seed=seed, site=site, **row)


def summary(rows):
    result = {}
    for row in rows:
        key = row["method"]
        site = row["site"]
        result.setdefault(key, {}).setdefault(site, []).append(row)
    for sites in result.values():
        for site, block in sites.items():
            if sorted(int(r["seed"]) for r in block) != list(distill.SEEDS):
                raise ValueError("Unmatched seeds")
            sites[site] = {
                k: float(np.mean([r[k] for r in block]))
                if all(r[k] is not None for r in block)
                else None
                for k in block[0]
                if k not in ("method", "site", "seed")
            }
    return result


@torch.inference_mode()
def profile(heads, digest):
    """Batch one, preprocessed tensor through encoder and grade/review output."""
    model, mean, scale = distill.restore("uncertainty", distill.SEEDS[0], digest)
    image = torch.zeros(1, 3, 224, 224)
    rows = {}
    for name in ood_data.ENCODERS:
        encoder = ood_data.ff.Encoder(name)
        big = name == "dinov3"
        nets = [encoder, *heads] if big else [encoder, model]
        samples = []
        for _ in range(25):
            start = perf_counter()
            x = encoder(image)
            if big:
                p = torch.stack([h(x[:, :384]) for h in heads]).softmax(-1).mean(0)
                _ = 1 - p.max(1).values
            else:
                z, _, _ = model((x - mean) / scale)
                _ = z.softmax(1)
            samples.append((perf_counter() - start) * 1000)
        rows[name] = {
            "parameters": sum(p.numel() for net in nets for p in net.parameters()),
            "median_ms": float(np.median(samples[5:])),
            "p90_ms": float(np.quantile(samples[5:], 0.9)),
        }
    return rows


def evaluate():
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        audit, heads, y, big, small, grades = study.study()
        previous = study.read(ood_data.OUTPUT / "teacher.json")
        result, teacher = study.teacher_scores(heads, y, big, grades)
        if audit != previous["audit"] or result["grading"] != previous["grading"]:
            raise ValueError("Changed teacher or cohorts")
        bank = ood.Distances(small["train"].numpy(), y.numpy())
        distances = {
            site: bank(x.numpy()) for site, x in small.items() if site != "train"
        }
        data = {"audit": audit, "teacher": result, "runs": {}}
        for seed in distill.SEEDS:
            data["runs"][str(seed)] = {
                arm: evaluate_student(
                    arm, seed, audit["split"], small, grades, teacher, distances
                )
                for arm in distill.ARMS
            }
            print("Evaluated", seed, flush=True)
        rows = list(flatten(data))
        data["means"] = summary(rows)
        data["cpu_one_thread"] = profile(heads, audit["split"])
        save_result("comparison.json", data, directory=OUTPUT)
        with (OUTPUT / "grading.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        print(data["cpu_one_thread"], flush=True)


if __name__ == "__main__":
    evaluate()
