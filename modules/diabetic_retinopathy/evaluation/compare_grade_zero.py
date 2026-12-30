"""Replay historical queues, quantify grade-zero transfer and rerank bootstrap draws."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_dro_defer as prev
from modules.diabetic_retinopathy.evaluation import compare_oracle_defer as oracle
from modules.diabetic_retinopathy.evaluation import grade_zero as gz
from modules.diabetic_retinopathy.evaluation import grade_zero_source as source
from modules.diabetic_retinopathy.evaluation import robust_metrics, shift_metrics
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training.train_grl import save_result

CONTRASTS = {
    "constrained_minus_original": ("constrained", "original"),
    "dro_minus_constrained": ("dro", "constrained"),
    "guarded_minus_constrained": ("guarded", "constrained"),
}


def paired(y, trials, draws):
    norm = gz.denominators(y)
    methods = {}
    for method, rows in trials.items():
        score, initial, backup = (np.stack(v) for v in zip(*rows, strict=True))
        if (
            score.shape != (len(mv.SEEDS), len(y))
            or not np.isfinite(score).all()
            or initial.shape != backup.shape
            or initial.shape != (*score.shape, len(norm))
        ):
            raise ValueError("Unmatched trials")
        methods[method] = (score, initial, backup - initial, norm)

    def changes(index):
        rates = {
            k: shift_metrics.estimate(v, index).mean(1) for k, v in methods.items()
        }
        return np.stack([rates[a] - rates[b] for a, b in CONTRASTS.values()], axis=1)

    point = changes(np.arange(len(y))[None])[0]
    boot = np.concatenate(
        [changes(ix) for ix in robust_metrics.resamples(y, draws, observed_only=True)]
    )
    return {
        name: {
            k: {
                "delta": float(point[j, i]),
                "ci95": np.quantile(boot[:, j, i], [0.025, 0.975]).tolist(),
            }
            for i, k in enumerate(gz.MEASURES)
        }
        for j, name in enumerate(CONTRASTS)
    }


def diagnostics(y, a, b, sent):
    eyes, p = [
        np.where(sent.reshape((-1,) + (1,) * (x.ndim - 1)), z, x)
        for x, z in zip(a, b, strict=True)
    ]
    return {
        **gz.profile(y, a[1].argmax(1), b[1].argmax(1), sent),
        **gz.ranking(y, eyes, p),
    }


def flatten(row):
    return {
        **{k: v for k, v in row.items() if k != "confusion"},
        **{
            f"n{i}{j}": v
            for i, r in enumerate(row["confusion"])
            for j, v in enumerate(r)
        },
    }


def analyze(
    site, arm, y, forecasts, routers, fitted, policy, history, records, trials, factor
):
    summaries = defaultdict(list)
    curves = defaultdict(list)
    ceiling = []
    for seed, (a, b) in zip(mv.SEEDS, forecasts, strict=True):
        x, z = a[1].argmax(1), b[1].argmax(1)
        ceiling.append(float(((x == 0) | (z == 0))[y == 0].mean()))
        for cap, queues in prev.referral_queues(a, seed, routers, fitted, policy):
            legacy, _, _ = prev.outcomes(y, x, z, queues, cap)
            for name, old in legacy.items():
                c = {"atto": 0, "dino": 100}.get(name, cap)
                if history.pop((site, arm, seed, c, name)) != old:
                    raise ValueError("Changed prior row")
                if name == "uniform":
                    w = np.full(len(y), risk.budget(len(y), cap) / len(y))
                elif name in ("atto", "dino"):
                    w = np.full(len(y), name == "dino")
                else:
                    w = risk.refer(queues[name], cap)
                row = gz.profile(y, x, z, w)
                for key in (
                    "patient_cost",
                    "patient_error",
                    "zero_recall",
                    "severe_miss_rate",
                ):
                    np.testing.assert_allclose(row[key], old[key], atol=1e-12)
                records.append(
                    {
                        "site": site,
                        "arm": arm,
                        "seed": seed,
                        "capacity": c,
                        "method": name,
                        **flatten(row),
                    }
                )
                if cap != 20:
                    continue
                if name != "uniform":
                    row = diagnostics(y, a, b, w)
                summaries[name].append(row)
                if arm == "original" and name == "patient":
                    trials["original"].append(
                        (queues[name], gz.terms(y, x), gz.terms(y, z))
                    )
                if arm == prev.PRIMARY and name in ("constrained", "dro"):
                    trials[name].append((queues[name], gz.terms(y, x), gz.terms(y, z)))
                    if name == "constrained":
                        ax, bx = [gz.decision(p, factor) for p in (a[1], b[1])]
                        trials["guarded"].append(
                            (queues[name], gz.terms(y, ax), gz.terms(y, bx))
                        )
                        for guard in (True, False):
                            for f, values in gz.sweep(y, a[1], b[1], w, guard).items():
                                curves["guarded" if guard else "open", f].append(values)
    result = {
        "methods": {k: gz.average(rows) for k, rows in summaries.items()},
        "free_zero_recall": float(np.mean(ceiling)),
    }
    if curves:
        result["sweep"] = {
            mode: {str(f): gz.average(curves[mode, str(f)]) for f in gz.GRID}
            for mode in ("guarded", "open")
        }
    return result


def contrasts(block, y, trials, factor):
    joint = block[prev.PRIMARY]
    means = {
        "original": block["original"]["methods"]["patient"],
        "guarded": joint["sweep"]["guarded"][str(factor)],
        **joint["methods"],
    }
    estimates = paired(y, trials, prev.DRAWS)
    for name, (a, b) in CONTRASTS.items():
        for k, v in estimates[name].items():
            np.testing.assert_allclose(
                v["delta"], means[a][k] - means[b][k], atol=1e-12
            )
    return estimates


@torch.no_grad()
def evaluate():
    setting = oof.study.read(source.OUTPUT / "threshold.json")
    factor = setting["factor"]
    if setting["prior"] != prev.study.fingerprint() or setting["margin"] != gz.LIMIT:
        raise ValueError("Changed source setup")
    history = oracle.controls()
    records = []
    sites = {}
    trials = defaultdict(lambda: defaultdict(list))
    labels = {}
    for (
        site,
        grades,
        arm,
        forecasts,
        routers,
        fitted,
        policy,
    ) in prev.frozen_forecasts():
        y = grades.numpy().max(1)
        if not np.array_equal(labels.setdefault(site, y), y):
            raise ValueError("Patient order changed")
        sites.setdefault(site, {})[arm] = analyze(
            site,
            arm,
            y,
            forecasts,
            routers,
            fitted,
            policy,
            history,
            records,
            trials[site],
            factor,
        )
    if history:
        raise ValueError("Incomplete historical replay")
    results = {}
    for site, block in sites.items():
        y = labels[site]
        results[site] = {
            "counts": np.bincount(y, minlength=5).tolist(),
            "arms": block,
            "paired": contrasts(block, y, trials[site], factor),
        }
        print(site, "complete", flush=True)
    save_result(
        "comparison.json",
        {
            "factor": factor,
            "draws": prev.DRAWS,
            "replayed": len(records),
            "sites": results,
        },
        directory=source.OUTPUT,
    )
    with (source.OUTPUT / "runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
