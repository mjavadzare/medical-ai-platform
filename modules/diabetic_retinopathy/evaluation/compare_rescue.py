"""Replay matched queues and separate rescued cases from new misses."""

import csv
from collections import defaultdict

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import asymmetric_cascade as asym
from modules.diabetic_retinopathy.evaluation import compare_dro_defer as frozen
from modules.diabetic_retinopathy.evaluation import compare_risk_cascade as prior
from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.evaluation import robust_metrics, shift_metrics
from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import dro_defer as dro
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training import severe_rescue as rescue
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = rescue.OUTPUT
EXTRA = {
    "blend": {"weight": 0.5, "threshold": None},
    "promote_50": {"weight": 0, "threshold": 0.5},
    "promote_20": {"weight": 0, "threshold": 0.2},
    "combined": {"weight": 0.5, "threshold": 0.2},
}
METRICS = (
    "severe_miss_rate",
    "severe_to_zero",
    "overcall_rate",
    "patient_cost",
    "asymmetric",
    "patient_error",
)
PAIRED = ("constrained", "selected", "dro", "benefit", *EXTRA)
DRAWS = 2000


def terms(y, p):
    cost, over, miss = risk.losses(y, p).T
    return np.column_stack(
        (miss, (y >= 3) & (p == 0), over, cost, asym.COST[y, p], y != p)
    )


def denominator(y):
    n = len(y)
    high = int((y >= 3).sum())
    if not 0 < high < n:
        raise ValueError("Missing severity group")
    return np.array([high, high, n - high, n, n, n])


def measure(y, pred, student, base, sent, original):
    high = y >= 3
    rates = terms(y, pred).sum(0) / denominator(y)
    matrix = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5)
    return {
        **dict(zip(METRICS, rates.tolist(), strict=True)),
        "referred": int(sent.sum()),
        "replaced": int((sent & ~original).sum()),
        "promoted": int((~sent & (student < 3) & (pred >= 3)).sum()),
        "saved": int((high & (base < 3) & (pred >= 3)).sum()),
        "new_misses": int((high & (base >= 3) & (pred < 3)).sum()),
        "new_overcalls": int((~high & (base < 3) & (pred >= 3)).sum()),
        "removed_overcalls": int((~high & (base >= 3) & (pred < 3)).sum()),
        **dict(zip(prior.CELLS, matrix.ravel().tolist(), strict=True)),
    }


def intervals(y, trials, means, draws):
    inputs = {}
    for name, rows in trials.items():
        scores, retained, expert = (np.stack(col) for col in zip(*rows, strict=True))
        inputs[name] = (scores, retained, expert - retained, denominator(y))
        point = shift_metrics.estimate(inputs[name], np.arange(len(y))[None]).mean(
            (0, 1)
        )
        np.testing.assert_allclose(point, [means[name][k] for k in METRICS], atol=1e-12)
    chunks = defaultdict(list)
    for ix in robust_metrics.resamples(y, draws, observed_only=True):
        base = shift_metrics.estimate(inputs["constrained"], ix).mean(1)
        for name, trial in inputs.items():
            if name != "constrained":
                chunks[name].append(shift_metrics.estimate(trial, ix).mean(1) - base)
    return {
        name: {
            k: {"delta": means[name][k] - means["constrained"][k], "ci95": bounds}
            for k, bounds in zip(
                METRICS,
                np.quantile(np.concatenate(rows), [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        }
        for name, rows in chunks.items()
    }


def historical_gates(site, counts, reference):
    result = {}
    for folder, name in (
        ("risk_cascade", "agreement"),
        ("asymmetric_cascade", "selected"),
    ):
        old = oof.study.read(OUTPUT.parent / folder / "comparison.json")["sites"][site]
        budget = max(old["budgets"], key=int)
        values = old["budgets"][budget]
        row = values.get("methods", values)[name]
        matrix = np.array(row["confusion"])
        np.testing.assert_allclose(matrix.sum(1), counts, atol=1e-10)
        np.testing.assert_allclose(
            row["severe_miss_rate"], reference["severe_miss_rate"]
        )
        if old["counts"] != counts or row["referrals"] != reference["referred"]:
            raise ValueError("Mismatched historical screen")
        result[folder] = {
            "labels": int(budget),
            "method": name,
            "overcall_rate": float(matrix[:3, 3:].sum() / matrix[:3].sum()),
            "asymmetric": float((matrix * asym.COST).sum() / matrix.sum()),
            **{k: row[k] for k in METRICS if k in row},
        }
    return result


def assess(raw, batch, policy, history, records):
    site, grades, _, forecasts, routers, fitted, weights = batch
    y = grades.amax(1).numpy()
    counts = np.bincount(y, minlength=5).tolist()
    x = data.bilateral(raw["convnextv2"], len(y), 1)[:, 0]
    head = expit(dr.predict(x, policy["head"]))
    rows = defaultdict(list)
    trials = defaultdict(list)
    shared = []
    for seed, (a, b) in zip(mv.SEEDS, forecasts, strict=True):
        student = a[1].argmax(1)
        queues = prior.queue(seed, a, routers, fitted, weights)
        plans = {
            k: (queues[k], student)
            for k in ("constrained", "dro", "confidence", "direct")
        }
        plans.update(
            rescue.policies(
                *a,
                head,
                queues["constrained"],
                policy["routers"][str(seed)],
                {**policy["choices"], **EXTRA},
            )
        )
        original = risk.refer(queues["constrained"], 20)
        # Only retrospective counterfactuals and the all-expert control need all answers.
        expert = b[1].argmax(1)
        base = np.where(original, expert, student)
        shared.append(int(((y >= 3) & (student < 3) & (expert < 3)).sum()))
        for name, (score, retained) in {
            **plans,
            "atto": (None, student),
            "dino": (None, student),
        }.items():
            sent = (
                risk.refer(score, 20)
                if score is not None
                else np.full(len(y), name == "dino")
            )
            pred = np.where(sent, expert, retained)
            row = measure(y, pred, student, base, sent, original)
            if name in ("constrained", "dro"):
                np.testing.assert_array_equal(
                    [row[k] for k in prior.CELLS], history[site, seed, name]
                )
            if name in PAIRED:
                trials[name].append((score, terms(y, retained), terms(y, expert)))
            rows[name].append(row)
            records.append(
                {
                    "site": site,
                    "seed": seed,
                    "method": name,
                    "shared_misses": shared[-1],
                    **row,
                }
            )
    means = {k: prior.summarize(v) for k, v in rows.items()}
    paired = intervals(y, trials, means, DRAWS)
    success = bool(
        paired["selected"]["severe_miss_rate"]["ci95"][1] < 0
        and rescue.feasible(means["selected"], means["constrained"])
    )
    return {
        "counts": counts,
        "shared_misses": float(np.mean(shared)),
        "methods": means,
        "previous_gates": historical_gates(site, counts, means["constrained"]),
        "paired_vs_constrained": paired,
        "promising": success,
    }


@torch.no_grad()
def evaluate():
    policy = oof.study.read(OUTPUT / "policy.json")
    if policy["config"] != rescue.CONFIG or policy["prior_sha256"] != dro.fingerprint():
        raise ValueError("Changed source policy")
    history = prior.historical()
    records = []
    sites = {
        batch[0]: assess(raw, batch, policy, history, records)
        for raw, batch in frozen.frozen_batches(("joint",))
    }
    save_result(
        "comparison.json",
        {
            "draws": DRAWS,
            "supplement": EXTRA,
            "sites": sites,
            "cross_site": all(sites[k]["promising"] for k in frozen.SOURCES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
