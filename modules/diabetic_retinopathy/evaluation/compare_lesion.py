"""Evaluate the incremental value of a local specialist at fixed expert capacity."""

import csv
from collections import defaultdict

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as frozen
from modules.diabetic_retinopathy.evaluation import compare_rescue as prev
from modules.diabetic_retinopathy.evaluation import compare_risk_cascade as cascade
from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import representation_data as rep
from modules.diabetic_retinopathy.evaluation import robust_metrics
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import lesion_mil as mil
from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training import severe_rescue as rescue
from modules.diabetic_retinopathy.training import train_lesion as study
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = study.OUTPUT
CONTROLS = ("constrained", "dro", "miss", "combined", "promote_20")
PRIMARY = "complementary"
CONTRASTS = {
    "resolution": ("attention512", "attention224"),
    "attention": ("attention512", "mean512"),
    "weighting": ("complementary", "attention512"),
}


def rank_counts(positive, negative):
    """Count lower and tied negatives for each positive on each bootstrap draw."""
    order = np.argsort(negative, kind="stable")
    ordered = negative[order]
    return (
        order,
        np.searchsorted(ordered, positive),
        np.searchsorted(ordered, positive, side="right"),
    )


def auc_draws(ranks, high_counts, low_counts):
    order, left, right = ranks
    cumulative = np.pad(low_counts[:, order].cumsum(1), ((0, 0), (1, 0)))
    wins = (cumulative[:, left] + cumulative[:, right]) * 0.5
    return (high_counts * wins).sum(1) / (high_counts.sum(1) * low_counts.sum(1))


def paired_auc(y, scores, stats, draws, contrasts=CONTRASTS):
    high = y >= 3
    ranks = {
        name: [rank_counts(s[high], s[~high]) for s in seeds]
        for name, seeds in scores.items()
    }
    samples = defaultdict(list)
    for ix in robust_metrics.resamples(y, draws, observed_only=True):
        counts = np.stack([np.bincount(row, minlength=len(y)) for row in ix])
        a, b = counts[:, high], counts[:, ~high]
        for name, runs in ranks.items():
            samples[name].append(np.mean([auc_draws(r, a, b) for r in runs], axis=0))
    return {
        name: {
            "delta": stats[a]["auroc"] - stats[b]["auroc"],
            "ci95": np.quantile(
                np.concatenate(samples[a]) - np.concatenate(samples[b]), [0.025, 0.975]
            ).tolist(),
        }
        for name, (a, b) in contrasts.items()
    }


def paired(y, trials, means, draws, reference="constrained"):
    """Rerank each distinct queue once per draw, sharing it across specialists."""
    norm = prev.denominator(y)
    groups = defaultdict(list)
    for name, (queue, rows) in trials.items():
        groups[queue].append(name)
    chunks = defaultdict(list)
    for queue, names in groups.items():
        score = np.stack([row[0] for row in trials[names[0]][1]])
        arrays = []
        for name in names:
            q, base, expert = (
                np.stack(column) for column in zip(*trials[name][1], strict=True)
            )
            np.testing.assert_array_equal(q, score)
            arrays.append((base, expert - base))
        # Seed by patient by method by endpoint.
        initial, change = (np.stack(col, axis=2) for col in zip(*arrays, strict=True))
        for ix in robust_metrics.resamples(y, draws, observed_only=True):
            order = np.argsort(score[:, ix], axis=-1, kind="stable")
            sent = np.take_along_axis(
                np.broadcast_to(ix, order.shape), order[:, :, len(y) * 4 // 5 :], axis=2
            )
            # Multiplicities preserve repeated patients even across the budget boundary.
            values = np.zeros((len(ix), len(names), len(norm)))
            counts = np.stack([np.bincount(row, minlength=len(y)) for row in ix])
            for j in range(len(score)):
                referred = np.stack(
                    [np.bincount(row, minlength=len(y)) for row in sent[j]]
                )
                for weights, effects in ((counts, initial[j]), (referred, change[j])):
                    values += (weights @ effects.reshape(len(y), -1)).reshape(
                        values.shape
                    )
            values /= len(score) * norm
            for i, name in enumerate(names):
                chunks[name].append(values[:, i])
    samples = {key: np.concatenate(rows) for key, rows in chunks.items()}
    result = {}
    for name, x in samples.items():
        if name == reference:
            continue
        bounds = np.quantile(x - samples[reference], [0.025, 0.975], axis=0).T
        result[name] = {
            k: {"delta": means[name][k] - means[reference][k], "ci95": ci.tolist()}
            for k, ci in zip(prev.METRICS, bounds, strict=True)
        }
    return result


def diagnostic(y, low, score, original, miss):
    high = y >= 3
    shared = low & high
    return {
        "auroc": float(roc_auc_score(high, score)),
        "low_auroc": float(roc_auc_score(high[low], score[low]))
        if len(np.unique(high[low])) == 2
        else None,
        "shared": int(shared.sum()),
        "reached": int((original & shared).sum()),
        "miss_reached": int((miss & shared).sum()),
        "unrestricted_saved_50": int((shared & (score > 0.5)).sum()),
        "unrestricted_overcalls_50": int((low & ~high & (score > 0.5)).sum()),
    }


def aligned(site, grades):
    bank = regions.load(site.removesuffix("_strict"))
    mask = (
        bank["strict"] if site.endswith("_strict") else torch.ones_like(bank["strict"])
    )
    if not torch.equal(grades, bank["grades"][mask]):
        raise ValueError("Specialist cohort changed")
    return {"x": bank["x"][mask]}


def assess(
    raw,
    batch,
    policy,
    models,
    training,
    history,
    records,
    *,
    additional=None,
    primary=PRIMARY,
    contrasts=CONTRASTS,
    pair_reference=PRIMARY,
    shared_cutoffs=None,
):
    site, grades, _, forecasts, routers, fitted, weights = batch
    bank = aligned(site, grades)
    y = grades.amax(1).numpy()
    head = expit(
        dr.predict(rep.bilateral(raw["convnextv2"], len(y), 1)[:, 0], policy["head"])
    )
    stats = defaultdict(list)
    scores = defaultdict(list)
    rows = defaultdict(list)
    trials = {}
    for seed, (a, b) in zip(mv.SEEDS, forecasts, strict=True):
        student = a[1].argmax(1)
        queues = cascade.queue(seed, a, routers, fitted, weights)
        extra = rescue.policies(
            *a, head, queues["constrained"], policy["routers"][str(seed)], prev.EXTRA
        )
        queues["miss"] = extra["miss"][0]
        original = risk.refer(queues["constrained"], 20)
        miss = risk.refer(queues["miss"], 20)
        expert = b[1].argmax(1)
        base = np.where(original, expert, student)
        low = (student < 3) & (expert < 3)
        plans = {
            name: (name, queues[name], student, expert)
            for name in ("constrained", "dro", "miss")
        }
        for k in ("combined", "promote_20"):
            plans[k] = (k, *extra[k], expert)
        predictions = {
            name: mil.predict(models[name, seed], mil.bags(bank, name)).numpy().ravel()
            for name in mil.ARMS
        }
        if additional is not None:
            predictions.update(additional(seed, bank, raw))
        for name, score in predictions.items():
            stats[name].append(diagnostic(y, low, score, original, miss))
            scores[name].append(score)
            for queue in study.CONFIG["queues"]:
                threshold = training["arms"][name][queue]["selected"]["threshold"]
                tag = name if queue == "constrained" else name + "_miss"
                plans[tag] = (
                    queue,
                    queues[queue],
                    student,
                    study.review(a[1], b[1], score, threshold),
                )
            plans[name + "_fixed"] = (
                "constrained",
                queues["constrained"],
                student,
                study.review(a[1], b[1], score, 0.5),
            )
            if shared_cutoffs and name in shared_cutoffs:
                plans[name + "_shared"] = (
                    "constrained",
                    queues["constrained"],
                    student,
                    study.review(a[1], b[1], score, shared_cutoffs[name]),
                )
        for name, (queue, priority, retained, answer) in plans.items():
            sent = risk.refer(priority, 20)
            pred = np.where(sent, answer, retained)
            row = prev.measure(y, pred, student, base, sent, original)
            if name in CONTROLS:
                old = history[site, seed, name]
                np.testing.assert_allclose(
                    list(row.values()), [float(old[k]) for k in row], atol=1e-12, rtol=0
                )
            row["shared_saved"] = int(((y >= 3) & low & (pred >= 3)).sum())
            row["specialist_changes"] = int((sent & (answer != expert)).sum())
            rows[name].append(row)
            records.append({"site": site, "seed": seed, "method": name, **row})
            trials.setdefault(name, (queue, []))[1].append(
                (priority, prev.terms(y, retained), prev.terms(y, answer))
            )
    means = {k: cascade.summarize(v) for k, v in rows.items()}
    intervals = paired(y, trials, means, prev.DRAWS)
    success = bool(
        intervals[primary]["severe_miss_rate"]["ci95"][1] < 0
        and rescue.feasible(means[primary], means["constrained"])
    )
    diagnostics = {k: gz.average(v) for k, v in stats.items()}
    comparisons = {}
    if additional is not None:
        key = (
            "paired_vs_weak"
            if pair_reference == PRIMARY
            else f"paired_vs_{pair_reference}"
        )
        compare = [primary, pair_reference]
        if shared_cutoffs:
            compare.extend(name + "_shared" for name in shared_cutoffs)
        differences = paired(
            y,
            {k: trials[k] for k in compare},
            means,
            prev.DRAWS,
            pair_reference,
        )
        comparisons[key] = differences.pop(primary)
        if shared_cutoffs:
            comparisons["paired_shared_cutoff"] = differences
    return {
        **comparisons,
        "counts": np.bincount(y, minlength=5).tolist(),
        "methods": means,
        "diagnostics": diagnostics,
        "auroc_contrasts": paired_auc(y, scores, diagnostics, prev.DRAWS, contrasts),
        "paired_vs_constrained": intervals,
        "promising": success,
    }


@torch.no_grad()
def evaluate():
    training, models = study.load()
    policy = study.archived()
    with (prev.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        history = {
            (r["site"], int(r["seed"]), r["method"]): r for r in csv.DictReader(f)
        }
    records = []
    sites = {}
    for raw, batch in frozen.frozen_batches(("joint",)):
        sites[batch[0]] = assess(raw, batch, policy, models, training, history, records)
        print(batch[0], "verified", flush=True)
    save_result(
        "comparison.json",
        {
            "draws": prev.DRAWS,
            "primary": PRIMARY,
            "sites": sites,
            "cross_site": all(sites[k]["promising"] for k in frozen.SOURCES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
