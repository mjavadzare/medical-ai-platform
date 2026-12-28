"""Active label selection vs matched random and feedback baselines."""

import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation import active_calibration as active
from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_adaptive as prior
from modules.diabetic_retinopathy.evaluation import tta_controls as controls

OUTPUT = prior.OUTPUT.parent / "active_calibration"
MATCH = ["target", "sample", "model", "seed"]
REPLAY = [
    "coverage",
    "mean_size",
    "full_fraction",
    "empty_fraction",
    "mean_worst30",
    "retention",
    "error",
    "severe_miss",
    *(f"coverage_{i}" for i in range(5)),
]


def compare(p, y, source, pool, test):
    ids = np.r_[pool, test]
    if (
        len(pool) != 100
        or len(test) < 30
        or len(ids) != len(np.unique(ids))
        or ids.min() < 0
        or ids.max() >= len(y)
        or len(y) != len(p)
    ):
        raise ValueError("Invalid pool or evaluation indices")
    q, z = p[test], y[test]
    scores = 1 - q
    pred = q.argmax(1)

    def measure(members):
        return prior.set_counts(z, pred, members)

    yield "source", 0, 0, None, measure(scores <= source["sets"]["lac"]["90"])
    for method, n, cut, severe in active.acquisitions(p[pool], lambda i: y[pool[i]]):
        yield method, n, 0, severe, measure(scores <= cut)
    init = pool[: ac.WINDOW]
    initial = 1 - p[init, y[init]]
    for method in ("rolling", "aci"):
        sets = ac.rolling_sets(initial, scores, z, 1, method == "aci")
        yield method, ac.WINDOW, 1, int((y[init] >= 3).sum()), measure(sets)


def trials():
    for target, name, p, y, mask, source in prior.verified_models():
        for sample, idx in (
            ("screened", np.flatnonzero(mask)),
            ("full", np.arange(len(y))),
        ):
            for seed in ac.SEEDS:
                pool, test = ac.partition(idx, seed)
                for method, n, delay, severe, row in compare(p, y, source, pool, test):
                    yield dict(
                        target=target,
                        sample=sample,
                        model=name,
                        seed=seed,
                        method=method,
                        labels=n,
                        delay=delay,
                        queried_severe=severe,
                        **row,
                    )


def summarize(df):
    rates = df.assign(rate=df.hits / df.n)
    metrics = rates.assign(
        deviation=(rates.rate - 0.9).abs(), reached=rates.rate >= 0.9
    )
    additional = metrics.groupby(prior.KEYS, sort=False).agg(
        mean_abs_gap=("deviation", "mean"),
        at_target=("reached", "sum"),
        mean_severe_labels=("queried_severe", "mean"),
    )
    table = prior.summarize(df.assign(fallback=np.nan)).drop(columns="fallback_splits")
    return table.join(additional, on=prior.KEYS, validate="1:1")


def paired(df):
    rows = []
    for budget in (10, 20):
        a = df[(df.method == "active") & (df.labels == budget)].set_index(MATCH)
        for cost in (budget, 50, 100):
            b = df[(df.method == "random") & (df.labels == cost)].set_index(MATCH)
            b = b.reindex(a.index)
            if not a.n.equals(b.n) or not a.index.is_unique:
                raise ValueError("Unmatched splits")
            delta = pd.DataFrame(
                {
                    "gap": (a.hits / a.n - 0.9).abs() - (b.hits / b.n - 0.9).abs(),
                    "size": (a["size"] - b["size"]) / a.n,
                }
            )
            for key, group in delta.groupby(level=MATCH[:-1], sort=False):
                if len(group) != len(ac.SEEDS):
                    raise ValueError("Incomplete paired contrast")
                row = dict(
                    zip(MATCH[:-1], key, strict=True),
                    active_labels=budget,
                    random_labels=cost,
                )
                for metric, col in group.items():
                    row[metric + "_delta"] = col.mean()
                    row[metric + "_p10"] = col.quantile(0.1)
                    row[metric + "_p90"] = col.quantile(0.9)
                rows.append(row)
    return pd.DataFrame(rows)


def verify_replay(table, reference):
    expected = reference[
        (
            (reference.method == "lac")
            | ((reference.delay == 1) & reference.method.isin(["aci", "rolling"]))
        )
    ].copy()
    lac = expected.method == "lac"
    expected.loc[lac, "method"] = np.where(
        expected.loc[lac, "labels"] == 0, "source", "random"
    )
    observed = table[
        table.method.isin(["source", "aci", "rolling"])
        | ((table.method == "random") & (table.labels != 20))
    ]

    def ordered(data):
        return data.set_index(prior.KEYS)[REPLAY].sort_index()

    pd.testing.assert_frame_equal(
        ordered(observed), ordered(expected), check_dtype=False, rtol=0, atol=1e-9
    )


def evaluate():
    df = pd.DataFrame(trials())
    table = summarize(df)
    verify_replay(table, pd.read_csv(prior.OUTPUT / "summary.csv"))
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
            float_format="%.10g",
        )
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    evaluate()
