"""Independent patient audit with a development-only referral threshold."""

import json

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import asymmetric_cascade as policy
from modules.diabetic_retinopathy.evaluation import (
    compare_asymmetric_cascade as earlier,
)
from modules.diabetic_retinopathy.evaluation import compare_risk_cascade as cascade
from modules.diabetic_retinopathy.evaluation import severe_data as data
from modules.diabetic_retinopathy.evaluation import severe_risk as stats
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = 10
ACTIVE = {40: "projected_g1_75", 50: "agreement_g1_75"}


def forecast(records, seed):
    forecasts, routers, fitted, frozen = records
    a, b = forecasts[earlier.SEEDS.index(seed)]
    priority = cascade.queue(seed, a, routers, fitted, frozen)["constrained"]
    return a[1], b[1].argmax(1), priority


def prepare(raw, grades, records):
    source, _ = cascade.data.load_source()
    name = earlier.ENCODER
    fields = [cascade.heads.Field(v.x[name], v.y == 0) for v in source]
    y = grades.numpy().max(1)
    x = cascade.data.bilateral(raw[name], len(y), 1)[:, 0]
    fit, cal = np.random.default_rng(42).permutation(len(y))[:200].reshape(2, 100)
    controls = earlier.historical()
    settings = {}
    for seed in earlier.SEEDS:
        p, b, q = forecast(records, seed)
        sent = cascade.risk.refer(q, 20)
        pred = np.where(sent, b, p.argmax(1))
        cells = np.bincount(5 * y + pred, minlength=25)
        np.testing.assert_array_equal(
            cells, controls["eyepacs", 0, seed, -1, "constrained"]
        )
        settings[seed] = (p[fit], p[cal], float(q[sent].min()))
    return fields, x[fit], y[fit], x[cal], y[cal], settings


def gates(development, x):
    fields, train, grades, cal, y, _ = development
    query = np.vstack((cal, x))
    src = cascade.heads.transfer(fields, query)
    score = policy.ranks.fit_scores(fields, train, grades, query)["projected"]
    masks = policy.rank_masks(y, src, score)
    cutoff = policy.ranks.cutoff(score[: len(y)][y > 0], confidence=True)
    return masks, score[len(y) :] > cutoff


def decisions(masks, student, expert, sent):
    """Only the fixed specialist queue can use expert grades."""
    if (
        sent.dtype != bool
        or sent.shape != student.shape
        or expert.shape != student.shape
        or any(v.dtype != bool or v.shape != sent.shape for v in masks.values())
    ):
        raise ValueError("Unaligned decisions")
    base = np.where(sent, expert, student)
    out = {"constrained": base, "atto": student, "dino": expert}
    eligible = (~sent) & np.isin(student, [1, 2])
    for key, mask in masks.items():
        out[key] = np.where(eligible & mask, 0, base)
    return out


def measure(y, predictions, sent, workload):
    base = predictions["constrained"]
    rows = {}
    for key, pred in predictions.items():
        row = stats.events(y, pred, base)
        row["by_grade"] = {
            str(g): stats.events(y[ix], pred[ix], base[ix])
            for g in (3, 4)
            if (ix := y == g).any()
        }
        row["changed"] = int((base != pred).sum())
        row["confusion"] = (
            np.bincount(5 * y + pred, minlength=25).reshape(5, 5).tolist()
        )
        if workload:
            row.update(
                asymmetric=float(policy.COST[y, pred].mean()),
                patient_cost=float(cascade.risk.losses(y, pred)[:, 0].mean()),
                zero_recall=float((pred[y == 0] == 0).mean()),
                false_zero=float((pred[y > 0] == 0).mean()),
            )
        rows[key] = row
    return {"referrals": int(sent.sum()), "methods": rows}


def assess(site, raw, grades, records, development):
    workload = site.startswith("workload")
    y = grades.numpy().max(1)
    if not workload and (y < 3).any():
        raise ValueError("Nonsevere case in severe-only audit")
    x = cascade.data.bilateral(raw[earlier.ENCODER], len(y), 1)[:, 0]
    masks, confidence = gates(development, x)
    runs = {}
    for seed in earlier.SEEDS:
        p, b, q = forecast(records, seed)
        fit, cal, threshold = development[-1][seed]
        choices, log = policy.learn(development[4], fit, np.vstack((cal, p)), masks)
        if log["selected"][0] != ACTIVE.get(seed, "reference"):
            raise ValueError("Policy differs from development replay")
        choices["confidence"] = confidence
        student = p.argmax(1)
        sent = q >= threshold
        preds = decisions(choices, student, b, sent)
        run = {
            "threshold": threshold,
            "policies": {k: v[0] for k, v in log.items()},
            "fixed": measure(y, preds, sent, workload),
        }
        if workload:
            matched = cascade.risk.refer(q, 20)
            run["matched"] = measure(
                y, decisions(choices, student, b, matched), matched, True
            )
        elif site == "severe" and (seed == PRIMARY or seed in ACTIVE):
            alpha = stats.ALPHA if seed == PRIMARY else stats.ALPHA / len(ACTIVE)
            run["risk"] = stats.assess(
                y, preds["selected"], preds["constrained"], alpha
            )
        runs[str(seed)] = run
    return {"counts": np.bincount(y, minlength=5).tolist(), "runs": runs}


@torch.no_grad()
def evaluate():
    loaders = {
        "eyepacs": cascade.frozen.SOURCES["eyepacs"],
        "workload": lambda: data.load("workload"),
        "severe": lambda: data.load("severe"),
    }
    sites = {}
    for raw, (site, grades, _, *records) in cascade.frozen.frozen_batches(
        ("joint",), sources=loaders
    ):
        if site == "eyepacs":
            development = prepare(raw, grades, records)
            print("Replayed all development queues", flush=True)
        elif site != "eyepacs_strict":
            sites[site] = assess(site, raw, grades, records, development)
            print(site, sites[site]["counts"], flush=True)
    for site in data.SITES:
        for seed, run in sites[site]["runs"].items():
            for sample in sites.values():
                check = sample["runs"][seed]
                if (
                    run["policies"] != check["policies"]
                    or run["threshold"] != check["threshold"]
                ):
                    raise ValueError("Policy changed across cohorts")
    audit = json.loads((data.OUTPUT / "audit.json").read_text(encoding="utf8"))
    report = {
        "primary_seed": PRIMARY,
        "alpha": stats.ALPHA,
        "active_seeds": list(ACTIVE),
        "secondary_passes": all(
            sites["severe"]["runs"][str(k)]["risk"]["passes"] for k in ACTIVE
        ),
        "source": audit["sha256"],
        "sites": sites,
    }
    save_result("comparison.json", report, directory=data.OUTPUT)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
