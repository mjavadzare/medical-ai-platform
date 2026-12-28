"""Paired retrospective site calibration and label-feedback simulations."""

import json

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_conformal as previous
from modules.diabetic_retinopathy.evaluation import conformal as cp
from modules.diabetic_retinopathy.evaluation import fit_selective as prior
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.selective import features

OUTPUT = previous.OUTPUT.parent / "adaptive_conformal"
KEYS = ["target", "sample", "model", "method", "labels", "delay"]


def local(p, y, grid):
    """Fit on a calibration prefix only, retaining the source confidence grid."""
    pred = p.argmax(1)
    return {
        "sets": cp.set_limits(p, y),
        "risk": {"confidence": cp.certify_grid(grid, 1 - p.max(1), pred != y)},
        "severe": cp.severe_limits(p, y),
    }


def counts(y, pred, keep):
    severe = y >= 3
    return {
        "n": len(y),
        "accepted": int(keep.sum()),
        "errors": int((keep & (pred != y)).sum()),
        "severe": int(severe.sum()),
        "misses": int((keep & severe & (pred < 3)).sum()),
    }


def set_counts(y, pred, members):
    i = np.arange(len(y))
    size = members.sum(1)
    hit = members[i, y]
    keep = (size == 1) & members[i, pred]
    windows = np.lib.stride_tricks.sliding_window_view(hit, 30)
    return {
        **counts(y, pred, keep),
        "hits": int(hit.sum()),
        "size": int(size.sum()),
        "full": int((size == 5).sum()),
        "empty_count": int((size == 0).sum()),
        "worst30": float(windows.mean(1).min()),
        **{f"n{g}": int((y == g).sum()) for g in range(5)},
        **{f"hits{g}": int(((y == g) & hit).sum()) for g in range(5)},
    }


def fixed(p, y, scores, spec):
    pred = p.argmax(1)
    for key in cp.SETS:
        members = scores[key] <= spec["sets"][key]["90"]
        yield key, set_counts(y, pred, members)
    record = spec["risk"]["confidence"]
    keep = cp.retain(1 - p.max(1), record, 20)
    yield (
        "confidence20",
        {
            **counts(y, pred, keep),
            "fallback": int(record["chosen"]["20"] is None),
        },
    )
    crc = spec["severe"]["10"]
    yield (
        "crc10",
        {
            **counts(y, pred, cp.retain_severe(p, crc["cut"])),
            "fallback": int(crc["fallback"]),
        },
    )


def compare(p, y, source, pool, test):
    if (
        len(test) < 30
        or len(pool) != max(ac.BUDGETS)
        or len(np.unique(np.r_[pool, test])) != len(pool) + len(test)
    ):
        raise ValueError("Invalid calibration and evaluation split")
    q, z = p[test], y[test]
    scores = cp.scores(q)
    pred = q.argmax(1)
    grid = [r["cut"] for r in source["risk"]["confidence"]["grid"]]
    yield "all", 0, 0, counts(z, pred, np.ones(len(z), bool))
    yield (
        "prior80",
        0,
        0,
        counts(z, pred, 1 - q.max(1) < source["previous"]["confidence"]),
    )
    for n in (0, *ac.BUDGETS):
        ix = pool[:n]
        spec = local(p[ix], y[ix], grid) if n else source
        for key, row in fixed(q, z, scores, spec):
            yield key, n, 0, row

    ix = pool[: ac.WINDOW]
    initial = 1 - p[ix, y[ix]]
    for delay in ac.DELAYS:
        for method in ("rolling", "aci"):
            sets = ac.rolling_sets(initial, scores["lac"], z, delay, method == "aci")
            yield method, ac.WINDOW, delay, set_counts(z, pred, sets)


def summarize(df):
    """Pool numerators and denominators, with blanks where a rate is undefined."""
    by = df.groupby(KEYS, sort=False)
    if (
        not (by.size() == len(ac.SEEDS)).all()
        or not (by.seed.nunique() == len(ac.SEEDS)).all()
    ):
        raise ValueError("Missing or duplicated splits")
    totals = by.sum(min_count=1)
    out = pd.DataFrame(index=totals.index)
    out["splits"] = by.size()
    out["images_per_split"] = by.n.first()
    out["coverage"] = totals.hits / totals.n
    out["mean_size"] = totals["size"] / totals.n
    out["full_fraction"] = totals.full / totals.n
    out["empty_fraction"] = totals.empty_count / totals.n
    out["mean_worst30"] = by.worst30.mean()
    out["retention"] = totals.accepted / totals.n
    out["error"] = totals.errors / totals.accepted
    out["severe_miss"] = totals.misses / totals.severe
    out["fallback_splits"] = totals.fallback
    for g in range(5):
        out[f"coverage_{g}"] = totals[f"hits{g}"] / totals[f"n{g}"]
    rates = df.assign(rate=df.hits / df.n).groupby(KEYS, sort=False).rate
    for q in (10, 90):
        out[f"coverage_p{q}"] = rates.quantile(q / 100)
    return out.reset_index()


def trials(target, name, p, y, mask, source):
    for sample, idx in (
        ("screened", np.flatnonzero(mask)),
        ("full", np.arange(len(y))),
    ):
        for seed in ac.SEEDS:
            pool, test = ac.partition(idx, seed)
            for method, n, delay, row in compare(p, y, source, pool, test):
                yield dict(
                    target=target,
                    sample=sample,
                    model=name,
                    method=method,
                    labels=n,
                    delay=delay,
                    seed=seed,
                    **row,
                )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_models():
    locks = read(previous.OUTPUT / "locks.json")
    baseline = read(previous.OUTPUT / "comparison.json")
    old = read(prior.OUTPUT / "locks.json")
    if (
        previous.calibrate() != locks
        or locks["split_sha256"] != baseline["split_sha256"]
    ):
        raise ValueError("Source calibration changed")
    _, data, models = controls.verified()
    for target, (info, _, y, _, mask) in data.items():
        entry = baseline["targets"][target]
        if info != entry["audit"]:
            raise ValueError("Target sample changed")
        for name, (stats, inputs, heads) in models.items():
            batch = next(prior.predictions(heads, inputs[target], stats, "static"))
            spec = locks["methods"][name]
            arm = previous.summarize(y, [batch], spec, old["methods"][name]["static"])
            if arm != entry["models"][name]["static"]:
                raise ValueError("Source policy replay changed")
            print(target, name, "verified", flush=True)
            yield target, name, features(batch)[0], y, mask, spec


def replay():
    for args in verified_models():
        yield from trials(*args)


def evaluate():
    df = pd.DataFrame(replay())
    table = summarize(df)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name, frame in (
        ("summary", table),
        ("primary_splits", df[df.model == controls.PRIMARY]),
    ):
        frame.to_csv(
            OUTPUT / f"{name}.csv",
            index=False,
            float_format="%.10g",
            lineterminator="\n",
        )
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    evaluate()
