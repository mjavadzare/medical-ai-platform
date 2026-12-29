"""Replay locked controls and compare source thresholds and equal workloads."""

import csv

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import compare_distill as bench
from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import matched_referral as matched
from modules.diabetic_retinopathy.evaluation import ood
from modules.diabetic_retinopathy.training import distill, distill_oof, oof
from modules.diabetic_retinopathy.training.train_grl import save_result


def paired(new, old, draws=2000):
    """Resample one common set of images across methods and seeds per draw."""
    scores, errors = (np.stack(pair) for pair in zip(new, old, strict=True))
    if (
        scores.shape != errors.shape
        or scores.ndim != 3
        or scores.shape[1] != len(distill.SEEDS)
        or scores.shape[2] < 2
        or not np.isfinite(scores).all()
        or errors.dtype != bool
    ):
        raise ValueError("Expected paired scores and boolean errors")
    n = scores.shape[-1]
    k = n * 4 // 5

    def delta(ix):
        # method × seed × bootstrap draw × sampled image
        order = np.argsort(scores[:, :, ix], axis=-1, kind="stable")[..., :k]
        risk = np.take_along_axis(errors[:, :, ix], order, axis=-1).mean(-1)
        return risk[0] - risk[1]

    point = delta(np.arange(n))
    rng = np.random.default_rng(42)
    samples = rng.integers(n, size=(draws, n))
    boot = np.concatenate(
        [delta(samples[i : i + 100]).mean(0) for i in range(0, draws, 100)]
    )
    return {
        "delta": float(point.mean()),
        "per_seed": point.tolist(),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "draws": draws,
        "improved": int((point < 0).sum()),
        "tied": int((point == 0).sum()),
    }


def students(seed, audit, held, small, grades):
    for arm in (*distill.ARMS, *distill_oof.ARMS):
        if arm in distill.ARMS:
            model, mu, scale = distill.restore(arm, seed, audit["split"])
            auxiliary = arm == "uncertainty"
        else:
            model, mu, scale = distill_oof.restore(arm, seed, audit, held)
            auxiliary = distill_oof.ARMS[arm][0] == "uncertainty"
        probs, confidence, review = {}, {}, {}
        for site in grades:
            z, r, _ = model((small[site] - mu) / scale)
            probs[site], s = ood.prediction(z.double().numpy()[None])
            confidence[site] = s["confidence"]
            review[site] = r.numpy()
        if auxiliary:
            yield arm + "_confidence", probs, confidence
            yield arm, probs, review
        else:
            yield arm, probs, confidence


def check_history(rows, prior):
    old = [r for r in rows if not r["method"].startswith("oof_")]
    for name in ("grading", "matched80"):
        with (bench.OUTPUT / (name + ".csv")).open(encoding="utf-8") as stream:
            historical = list(csv.DictReader(stream))
        expected = {(r["method"], r["seed"], r["site"]): r for r in historical}
        seen = set()
        for row in old:
            if name == "grading" and row["method"] == "teacher":
                if any(
                    row[k] != v
                    for k, v in prior["teacher"]["grading"][row["site"]].items()
                ):
                    raise ValueError("Changed reference teacher")
                continue
            key = row["method"], str(row["seed"] or ""), row["site"]
            if key not in expected or key in seen:
                raise ValueError("Unexpected historical row")
            seen.add(key)
            for metric, value in expected[key].items():
                if metric in ("method", "site", "seed"):
                    continue
                field = "matched_" + metric if name == "matched80" else metric
                if row[field] != float(value):
                    raise ValueError(f"Changed {key} {field}")
        if seen != set(expected):
            raise ValueError("Incomplete replay")


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    audit = oof.inputs()[0]
    held = oof.restore(audit)
    cohort, heads, _, big, small, grades = study.study()
    prior = study.read(bench.OUTPUT / "comparison.json")
    if cohort != prior["audit"] or cohort["split"] != audit["split"]:
        raise ValueError("Changed study inputs")
    teacher, reference = {}, {}
    for site in grades:
        logits = torch.stack([h(big[site]) for h in heads])
        teacher[site], s = ood.prediction(logits.double().numpy())
        reference[site] = s["confidence"]
    rows, pairs = [], {}

    def collect(name, seed, p, scores):
        for site, grade in study.classification(grades, p, scores, reference).items():
            y = grades[site]
            fixed = matched.metrics(y, p[site], scores[site], reference[site])
            row = dict(method=name, seed=seed, site=site, **grade)
            row.update({"matched_" + k: v for k, v in fixed.items()})
            row["matched_error"] = fixed["errors"] / fixed["retained"]
            rows.append(row)
            if name in (
                "uncertainty",
                "soft",
                "oof_review",
                "oof_both",
                "oof_soft",
                "oof_grade",
            ):
                pairs.setdefault(site, {}).setdefault(name, []).append(
                    (scores[site], p[site].argmax(1) != y)
                )

    collect("teacher", None, teacher, reference)
    for seed in distill.SEEDS:
        for name, p, scores in students(seed, audit, held, small, grades):
            collect(name, seed, p, scores)
    check_history(rows, prior)
    means = bench.summary([r for r in rows if r["seed"] is not None])
    means["teacher"] = {
        r["site"]: {k: v for k, v in r.items() if k not in ("method", "site", "seed")}
        for r in rows
        if r["seed"] is None
    }
    changes = {}
    for site, methods in pairs.items():
        inputs = {
            m: tuple(np.stack(a) for a in zip(*runs, strict=True))
            for m, runs in methods.items()
        }
        changes[site] = {}
        for new, old in (
            ("oof_review", "uncertainty"),
            ("oof_review", "soft"),
            ("oof_both", "uncertainty"),
            ("oof_grade", "uncertainty"),
            ("oof_soft", "soft"),
        ):
            delta = paired(inputs[new], inputs[old])
            np.testing.assert_allclose(
                delta["delta"],
                means[new][site]["matched_error"] - means[old][site]["matched_error"],
                atol=1e-12,
            )
            changes[site][new + "_minus_" + old] = delta
    report = {
        "audit": cohort,
        "targets": oof.digest(held),
        "means": means,
        "matched_error_changes": changes,
    }
    save_result("comparison.json", report, directory=oof.OUTPUT)
    with (oof.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        len(rows),
        "rows. Primary comparison",
        changes["messidor2"]["oof_review_minus_uncertainty"],
    )


if __name__ == "__main__":
    evaluate()
