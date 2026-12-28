"""Apply locked rules on two cohorts, with separate online stress tests."""

import csv
import json

import numpy as np
from scipy.stats import binomtest

from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import fit_selective as prior
from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.fit_conformal import OUTPUT, calibrate
from modules.diabetic_retinopathy.evaluation.selective import (
    decisions,
    features,
    uncertainty,
)
from modules.diabetic_retinopathy.training.train_grl import save_result


def policy(y, pred, keep):
    # Reuse the previous study's denominators for all comparisons.
    row = decisions(y, pred, ~keep, 0.5)
    severe = int((y >= 3).sum())
    row.update(
        n=len(y),
        severe=severe,
        miss_fraction=row["kept_misses"] / severe if severe else None,
    )
    return row


def set_results(y, pred, members):
    size = members.sum(1)
    hit = members[np.arange(len(y)), y]
    agree = members[np.arange(len(y)), pred]
    counts = np.bincount(y, minlength=5)
    hits = np.bincount(y[hit], minlength=5)
    return {
        **policy(y, pred, (size == 1) & agree),
        "hits": int(hit.sum()),
        "set_coverage": float(hit.mean()),
        "mean_size": float(size.mean()),
        "empty": int((size == 0).sum()),
        "singletons": int((size == 1).sum()),
        "by_grade": [
            int(a) / int(b) if b else None for a, b in zip(hits, counts, strict=True)
        ],
    }


def exact(k, n):
    if not n:
        return None
    bounds = binomtest(k, n).proportion_ci(method="exact")
    return [float(bounds.low), float(bounds.high)]


def summarize(y, batches, lock, old):
    ps, xs = zip(*(features(b) for b in batches), strict=True)
    p = np.vstack(ps)
    x = np.vstack(xs)
    y = np.tile(y, len(ps))
    pred = p.argmax(1)
    rules = uncertainty(x, lock["error_model"])
    sets = {}
    for name, values in cp.scores(p).items():
        sets[name] = {
            level: set_results(y, pred, values <= cut)
            for level, cut in lock["sets"][name].items()
        }
    selective = {}
    for name, record in lock["risk"].items():
        selective[name] = {
            str(b): policy(y, pred, cp.retain(rules[name], record, b))
            for b in cp.BUDGETS
        }
    severe = {
        level: policy(y, pred, cp.retain_severe(p, spec["cut"]))
        for level, spec in lock["severe"].items()
    }
    previous = {
        name: policy(y, pred, s < old["limits"][name]["80"])
        for name, s in uncertainty(x, old["model"]).items()
    }
    return {
        "orders": len(ps),
        "sets": sets,
        "selective": selective,
        "severe": severe,
        "previous": previous,
        "all": policy(y, pred, np.ones(len(y), bool)),
    }


def intervals(arm):
    if arm["orders"] != 1:
        raise ValueError("Only independent image counts for static diagnostics")
    s = arm["sets"]["lac"]["90"]
    r = arm["selective"]["confidence"]["20"]
    m = arm["severe"]["10"]
    return {
        "set_coverage": exact(s["hits"], s["n"]),
        "selective_error": exact(r["kept_errors"], r["kept"]),
        "severe_misses": exact(m["kept_misses"], m["severe"]),
    }


def check_prior(arm, earlier):
    if (
        arm["orders"] != earlier["orders"]
        or arm["all"]["risk"] != earlier["full_error"]
        or arm["all"]["kept_misses"] != earlier["misses"]
    ):
        raise ValueError("Changed full-coverage predictions")
    for name, r in arm["previous"].items():
        expected = earlier["rules"][name]["transferred"]["80"]
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError("Previous referral rule changed")


def target(data, models, locks, previous, earlier):
    info, _, y, _, mask = data
    if info != earlier["audit"]:
        raise ValueError("Unexpected target")
    result = {"audit": info, "models": {}}
    for name, (stats, inputs, heads) in models.items():
        x = inputs[info["target"]]
        lock = locks["methods"][name]
        arms = {}
        for mode in online.METHODS:
            old = previous["methods"][name][mode]
            arm = summarize(y, prior.predictions(heads, x, stats, mode), lock, old)
            check_prior(arm, earlier["methods"][name][mode])
            arms[mode] = arm
            if name == controls.PRIMARY and mode == "static":
                result["interval_95"] = intervals(arm)
                result["screened"] = summarize(
                    y[mask], prior.predictions(heads, x[mask], stats, mode), lock, old
                )
        result["models"][name] = arms
    return result


def policies(arm):
    yield "full", "argmax", "", arm["all"]
    for name, row in arm["previous"].items():
        yield "previous", name, "80", row
    for group in ("sets", "selective"):
        for name, levels in arm[group].items():
            for level, row in levels.items():
                yield group, name, level, row
    for level, row in arm["severe"].items():
        yield "severe", "crc", level, row


def rows(results):
    for cohort, entry in results.items():
        for model, arms in entry["models"].items():
            for mode, arm in arms.items():
                for family, name, level, row in policies(arm):
                    yield {
                        "target": cohort,
                        "model": model,
                        "adaptation": mode,
                        "family": family,
                        "rule": name,
                        "nominal_percent": level,
                        "orders": arm["orders"],
                        "images_per_order": row["n"] // arm["orders"],
                        **{
                            k: row.get(k)
                            for k in (
                                "set_coverage",
                                "mean_size",
                                "coverage",
                                "risk",
                                "mae",
                                "error_capture",
                                "severe_coverage",
                                "retained_miss_rate",
                                "miss_fraction",
                            )
                        },
                        **{
                            k + "_per_order": row[k] / arm["orders"]
                            if k in row
                            else None
                            for k in (
                                "empty",
                                "singletons",
                                "kept",
                                "kept_errors",
                                "kept_misses",
                            )
                        },
                        **{
                            f"set_coverage_grade_{i}": v
                            for i, v in enumerate(row.get("by_grade", [None] * 5))
                        },
                    }


def evaluate():
    locked = json.loads((OUTPUT / "locks.json").read_text(encoding="utf-8"))
    if calibrate() != locked:
        raise ValueError("Conformal calibration changed")
    previous = json.loads((prior.OUTPUT / "locks.json").read_text(encoding="utf-8"))
    earlier = json.loads((prior.OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    if locked["split_sha256"] != earlier["split_sha256"]:
        raise ValueError("Changed APTOS manifest")
    _, data, models = controls.verified()
    results = {}
    for t, entry in data.items():
        results[t] = target(entry, models, locked, previous, earlier["targets"][t])
        print(t, results[t]["interval_95"], flush=True)
    save_result(
        "comparison.json",
        {
            "split_sha256": locked["split_sha256"],
            "primary": controls.PRIMARY,
            "targets": results,
        },
        directory=OUTPUT,
    )
    table = list(rows(results))
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    evaluate()
