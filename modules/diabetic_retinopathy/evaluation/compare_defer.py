"""Compare matched routing policies with actual fallback predictions."""

import csv

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import compare_oof as previous
from modules.diabetic_retinopathy.evaluation import matched_referral as matched
from modules.diabetic_retinopathy.evaluation import ood, selective
from modules.diabetic_retinopathy.training import defer, distill, oof
from modules.diabetic_retinopathy.training import defer_folds as folds
from modules.diabetic_retinopathy.training.train_grl import save_result


def metrics(y, student, teacher, keep):
    if keep.dtype != bool or keep.shape != y.shape:
        raise ValueError("Invalid referral mask")
    wrong, missed = defer.outcomes(y, student)
    other, other_missed = defer.outcomes(y, teacher)
    err, severe = defer.outcomes(y, np.where(keep, student, teacher))
    return {
        "retained": int(keep.sum()),
        "accepted_errors": int((wrong & keep).sum()),
        "accepted_misses": int((missed & keep).sum()),
        "fixed": int((~keep & wrong & ~other).sum()),
        "introduced": int((~keep & ~wrong & other).sum()),
        "misses_fixed": int((~keep & missed & ~other_missed).sum()),
        "misses_introduced": int((~keep & ~missed & other_missed).sum()),
        "system_errors": int(err.sum()),
        "system_misses": int(severe.sum()),
        **{
            f"cost_{w}": float(defer.cost(err, severe, w).mean()) for w in defer.WEIGHTS
        },
    }


def paired(scores, baseline, excess, draws=2000):
    """Teacher cost cancels. Sum retained student excess over ALL images."""
    if (
        scores.shape != baseline.shape
        or scores.shape != excess.shape
        or scores.ndim != 2
        or scores.shape[0] != len(distill.SEEDS)
        or scores.shape[1] < 2
        or not np.isfinite([scores, baseline, excess]).all()
        or draws < 1
    ):
        raise ValueError("Expected matched finite seed by image data")
    n = scores.shape[1]
    budget = n * 4 // 5

    def difference(ix):
        def retained(score):
            order = np.argsort(score[:, ix], kind="stable", axis=-1)[..., :budget]
            return np.take_along_axis(excess[:, ix], order, axis=-1).sum(-1)

        return (retained(scores) - retained(baseline)) / n

    point = difference(np.arange(n))
    ix = np.random.default_rng(42).integers(n, size=(draws, n))
    samples = np.concatenate(
        [difference(ix[i : i + 100]).mean(0) for i in range(0, draws, 100)]
    )
    return {
        "delta": float(point.mean()),
        "per_seed": point.tolist(),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "draws": draws,
    }


def replay(history, name, seed, site, y, p, score, ref, grading):
    key = name, str(seed or ""), site
    old = history.pop(key)
    fixed = matched.metrics(y, p, score, ref)
    values = {**grading, **{"matched_" + k: v for k, v in fixed.items()}}
    values["matched_error"] = fixed["errors"] / fixed["retained"]
    for k, value in values.items():
        if float(old[k]) != value:
            raise ValueError(f"Changed {key} {k}")


def summarize(rows):
    means = {}
    for row in rows:
        means.setdefault(row["policy"], {}).setdefault(row["site"], {}).setdefault(
            row["method"], []
        ).append(row)
    for sites in means.values():
        for methods in sites.values():
            for name, block in methods.items():
                seeds = [None] if name == "teacher_only" else list(distill.SEEDS)
                if [r["seed"] for r in block] != seeds:
                    raise ValueError("Unmatched seeds")
                methods[name] = {
                    k: float(np.mean([r[k] for r in block]))
                    for k in block[0]
                    if k not in ("policy", "site", "method", "seed")
                }
    return means


@torch.no_grad()
def compute():
    audit = oof.inputs()[0]
    held = oof.restore(audit)
    routers = study.read(folds.OUTPUT / "routers.json")
    source = study.read(folds.OUTPUT / "folds.json")
    if source != routers["folds"] or source["key"] != folds.key(audit, held):
        raise ValueError("Router source mismatch")
    cohort, heads, _, big, small, grades = study.study()
    prior = study.read(oof.OUTPUT / "comparison.json")
    if cohort != prior["audit"] or prior["targets"] != source["key"]["teacher"]:
        raise ValueError("Historical cohort mismatch")
    with (oof.OUTPUT / "runs.csv").open(encoding="utf-8") as f:
        history = {(r["method"], r["seed"], r["site"]): r for r in csv.DictReader(f)}
    teacher, ref = {}, {}
    for site in grades:
        logits = torch.stack([h(big[site]) for h in heads])
        teacher[site], s = ood.prediction(logits.double().numpy())
        ref[site] = s["confidence"]
    rows = []
    samples = {site: [] for site in grades if site != "cal"}

    def collect(name, seed, probs, scores, historical):
        cut = selective.thresholds(scores["cal"])["80"]
        if historical:
            grading = study.classification(grades, probs, scores, ref)
        for site in samples:
            y, p, score = grades[site], probs[site], scores[site]
            pred = p.argmax(1)
            expert = teacher[site].argmax(1)
            if historical:
                replay(history, name, seed, site, y, p, score, ref[site], grading[site])
            if name == "teacher":
                policies = [("standalone", "teacher_only", np.zeros(len(y), bool))]
            else:
                policies = [
                    ("matched", name, matched.accept(score)),
                    ("threshold", name, score < cut),
                ]
                if name == "soft":
                    policies.append(("standalone", "soft_only", np.ones(len(y), bool)))
            for policy, method, keep in policies:
                rows.append(
                    dict(
                        policy=policy,
                        method=method,
                        site=site,
                        seed=seed,
                        **metrics(y, pred, expert, keep),
                    )
                )

    def loss(site, prob):
        return defer.cost(*defer.outcomes(grades[site], prob.argmax(1)))

    collect("teacher", None, teacher, ref, True)
    for seed in distill.SEEDS:
        for name, p, s in previous.students(seed, audit, held, small, grades):
            collect(name, seed, p, s, True)
            if name != "soft":
                continue
            models = routers["runs"][str(seed)]["models"]
            scores = {site: defer.scores(x, models) for site, x in p.items()}
            for method in scores["cal"]:
                collect(
                    method, seed, p, {k: v[method] for k, v in scores.items()}, False
                )
            for site, block in samples.items():
                block.append(
                    (
                        scores[site]["gain_5"],
                        s[site],
                        loss(site, p[site]) - loss(site, teacher[site]),
                    )
                )
    if history:
        raise ValueError("Incomplete historical replay")
    means = summarize(rows)
    changes = {}
    for site, block in samples.items():
        change = paired(*[np.stack(v) for v in zip(*block, strict=True)])
        methods = means["matched"][site]
        np.testing.assert_allclose(
            change["delta"],
            methods["gain_5"]["cost_5"] - methods["soft"]["cost_5"],
            atol=1e-12,
        )
        changes[site] = change
    report = {
        "cohort": cohort,
        "students": source["students"],
        "means": means,
        "gain_5_minus_soft": changes,
    }
    return report, rows


def evaluate():
    report, rows = compute()
    save_result("comparison.json", report, directory=folds.OUTPUT)
    with (folds.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows", report["gain_5_minus_soft"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
