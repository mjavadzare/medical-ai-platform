"""Matched random, active, adaptive and semi-supervised calibration trials."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import active_calibration
from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_active as active
from modules.diabetic_retinopathy.evaluation import compare_adaptive as prior
from modules.diabetic_retinopathy.evaluation import semi_conformal as semi
from modules.diabetic_retinopathy.evaluation import tta_controls as controls

OUTPUT = active.OUTPUT.parent / "semi_conformal"
KEYS = [*prior.KEYS, "unlabeled"]


def fit_pool(p, grades, n, u):
    """Read exactly n grade entries, even when extra labels exist for replay."""
    if n not in active_calibration.BUDGETS or u < 0 or n + u > len(p):
        raise ValueError("Invalid calibration budget")
    labels = np.array([grades(i) for i in range(n)])
    return semi.cutoffs(p[: n + u], labels), int((labels >= 3).sum())


def compare(key, p, y, source, pool, test):
    # Prior replay validates pool/test indices. Its results never feed back into fitting.
    for method, n, delay, severe, row in active.compare(p, y, source, pool, test):
        extra = (
            100 - n
            if method in ("entropy", "diversity", "stratified", "active", "unweighted")
            else 0
        )
        yield dict(
            **key,
            method=method,
            labels=n,
            delay=delay,
            unlabeled=extra,
            queried_severe=severe,
            **row,
        )
    q = p[test]
    pred = q.argmax(1)
    for n in active_calibration.BUDGETS:
        for u in (20, 40, 80) if n == 20 else (100 - n,):
            limits, severe = fit_pool(p[pool], lambda i: y[pool[i]], n, u)
            for method, cut in limits.items():
                row = prior.set_counts(y[test], pred, 1 - q <= cut)
                yield dict(
                    **key,
                    method=method,
                    labels=n,
                    delay=0,
                    unlabeled=u,
                    queried_severe=severe,
                    **row,
                )


def summarize(df):
    parts = []
    for u, block in df.groupby("unlabeled", sort=False):
        table = active.summarize(block.drop(columns="unlabeled"))
        table.insert(5, "unlabeled", u)
        parts.append(table)
    gaps = (0.9 - df.hits / df.n).clip(lower=0)
    shortfall = df.assign(shortfall=gaps).groupby(KEYS).shortfall.mean()
    return pd.concat(parts, ignore_index=True).join(shortfall, on=KEYS, validate="1:1")


def check_prior(table, reference):
    old = table[~table.method.isin(semi.METHODS)].drop(
        columns=["unlabeled", "shortfall"]
    )

    def ordered(frame):
        return frame.set_index(prior.KEYS).sort_index()

    pd.testing.assert_frame_equal(
        ordered(old), ordered(reference), check_dtype=False, rtol=0, atol=1e-9
    )


def paired(df):
    """Candidate minus reference within the same seed, cohort, screen and model."""
    rows = []
    for n in (10, 20, 25, 50):

        def arm(name, budget):
            sub = df[(df.method == name) & (df.labels == budget)]
            if name in semi.METHODS:
                sub = sub[sub.unlabeled == 100 - budget]
            return sub.set_index(active.MATCH).sort_index()

        a = arm("semicp", n)
        for method, budget in [("random", k) for k in sorted({n, 50, 100})] + [
            ("active", n),
            ("rank_control", n),
        ]:
            b = arm(method, budget)
            if (
                not a.n.equals(b.n)
                or not a.index.is_unique
                or not a.severe.equals(b.severe)
            ):
                raise ValueError("Mismatched evaluation samples")
            x = 0.9 - a.hits / a.n
            y = 0.9 - b.hits / b.n
            delta = pd.DataFrame(
                {
                    "gap": x.abs() - y.abs(),
                    "shortfall": x.clip(lower=0) - y.clip(lower=0),
                    "size": (a["size"] - b["size"]) / a.n,
                }
            )
            for key, group in delta.groupby(level=active.MATCH[:-1]):
                if set(group.index.get_level_values("seed")) != set(ac.SEEDS):
                    raise ValueError("Incomplete paired splits")
                row = dict(
                    zip(active.MATCH[:-1], key, strict=True),
                    labels=n,
                    reference=method,
                    reference_labels=budget,
                )
                for metric, column in group.items():
                    row[metric + "_delta"] = column.mean()
                    row[metric + "_p10"] = column.quantile(0.1)
                    row[metric + "_p90"] = column.quantile(0.9)
                rows.append(row)
    return pd.DataFrame(rows)


def evaluate():
    df = pd.DataFrame(row for args in active.partitions() for row in compare(*args))
    table = summarize(df)
    check_prior(table, pd.read_csv(active.OUTPUT / "summary.csv"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("summary", table),
        ("paired", paired(df)),
        ("primary_splits", df[df.model == controls.PRIMARY]),
    ):
        frame.to_csv(
            OUTPUT / f"{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.13g",
        )
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    evaluate()
