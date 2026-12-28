"""Compare source-only weighted sets with the locked local calibration studies."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import adaptive_conformal as ac
from modules.diabetic_retinopathy.evaluation import compare_active as active
from modules.diabetic_retinopathy.evaluation import compare_adaptive as prior
from modules.diabetic_retinopathy.evaluation import compare_semi_conformal as semi
from modules.diabetic_retinopathy.evaluation import fit_conformal as fit
from modules.diabetic_retinopathy.evaluation import fit_selective
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation import weighted_conformal as wcp
from modules.diabetic_retinopathy.evaluation.selective import features

OUTPUT = semi.OUTPUT.parent / "weighted_conformal"
BUDGETS = (20, 50, 100)
DIAGNOSTICS = ["ess", "largest_weight", "query_mass", "infinite_fraction", "domain_auc"]
REFERENCES = (
    ("source", 0, 0),
    ("random", 20, 0),
    ("random", 50, 0),
    ("random", 100, 0),
    ("active", 20, 80),
    ("semicp", 20, 80),
    ("aci", 50, 0),
)


def probabilities(heads, x, stats):
    batch = next(fit_selective.predictions(heads, x, stats, "static"))
    return features(batch)[0]


def inputs():
    """Recover disjoint fit/calibration rows and the same representations on both sides."""
    _, datasets, models = controls.verified()
    frames, digest = fit.partitions()
    locks = prior.read(fit.OUTPUT / "locks.json")
    if locks["split_sha256"] != digest or locks["seeds"] != list(fit.SEEDS):
        raise ValueError("Changed source manifest")
    val = frames["val"]
    y = val.diagnosis.to_numpy()
    if set(val.group_id) & set(frames["train"].group_id):
        raise ValueError("Source split overlaps training")
    train, cal = fit.verify_groups(y, val.group_id.to_numpy(), locks["groups"])
    for name, _, _, _, x, _ in controls.sources(frames, digest):
        model = controls.SINGLE.get(name, name)
        stats, targets, heads = models[model]
        spec = locks["methods"][model]
        p_fit = probabilities(heads, x[train], stats)
        p_cal = probabilities(heads, x[cal], stats)
        scores = 1 - p_cal[np.arange(len(cal)), y[cal]]
        uniform = wcp.thresholds(scores, np.ones(len(cal)), np.ones(1))
        if uniform[0] != spec["sets"]["lac"]["90"]:
            raise ValueError("Uniform weighting changed source LAC")
        for site, (_, _, labels, _, mask) in datasets.items():
            target = targets[site]
            p = probabilities(heads, target, stats)
            reps = {
                "probability": (p_fit, p_cal, p),
                "embedding": (x[train].numpy(), x[cal].numpy(), target.numpy()),
            }
            print(site, model, flush=True)
            yield site, model, p, labels, mask, spec, scores, reps


def weighted(scores, reps, pool, test):
    """Estimate ratios without receiving any target grades."""
    ids = np.r_[pool, test]
    if (
        len(pool) != 100
        or not len(test)
        or len(np.unique(ids)) != len(ids)
        or ids.min() < 0
    ):
        raise ValueError("Invalid or overlapping target split")
    for representation, (src, cal, target) in reps.items():
        if ids.max() >= len(target) or len(cal) != len(scores):
            raise ValueError("Mismatched representation rows")
        query = target[test]
        for n in BUDGETS:
            a, b, auc = wcp.log_ratios(src, target[pool[:n]], cal, query)
            for clipped in (False, True):
                cuts, info = wcp.predict(scores, a, b, clipped=clipped)
                method = "wcp_" + representation + ("_clip" if clipped else "")
                yield method, n, cuts, dict(domain_auc=auc, **info)


def trials():
    for site, model, p, y, mask, spec, scores, reps in inputs():
        for sample, indices in (
            ("screened", np.flatnonzero(mask)),
            ("full", np.arange(len(y))),
        ):
            for seed in ac.SEEDS:
                pool, test = ac.partition(indices, seed)
                key = {"target": site, "sample": sample, "model": model, "seed": seed}
                predicted = p[test].argmax(1)
                for name, n, cuts, info in weighted(scores, reps, pool, test):
                    members = 1 - p[test] <= cuts[:, None]
                    row = prior.set_counts(y[test], predicted, members)
                    yield dict(
                        **key,
                        method=name,
                        labels=0,
                        delay=0,
                        unlabeled=n,
                        queried_severe=None,
                        **row,
                        **info,
                    )
                yield from semi.compare(key, p, y, spec, pool, test)


def summarize(df):
    table = semi.summarize(df.drop(columns=DIAGNOSTICS))
    diagnostics = df.groupby(semi.KEYS)[DIAGNOSTICS].mean()
    return table.join(diagnostics, on=semi.KEYS, validate="1:1")


def verify(table, previous):
    replay = table[~table.method.str.startswith("wcp_")].drop(columns=DIAGNOSTICS)

    def ordered(d):
        return d.set_index(semi.KEYS).sort_index()

    pd.testing.assert_frame_equal(
        ordered(replay), ordered(previous), check_dtype=False, rtol=0, atol=1e-9
    )


def paired(df):
    """Primary probability-weighted method minus comparators on identical splits."""

    def arm(name, n, u):
        selected = df[(df.method == name) & (df.labels == n) & (df.unlabeled == u)]
        return selected.set_index(active.MATCH).sort_index()

    a = arm("wcp_probability", 0, 100)
    rows = []
    for ref, n, u in REFERENCES:
        b = arm(ref, n, u)
        if (
            a.empty
            or not a.index.is_unique
            or not a.n.equals(b.n)
            or not a.severe.equals(b.severe)
        ):
            raise ValueError("Unmatched reference")
        x = a.hits / a.n
        y = b.hits / b.n
        changes = pd.DataFrame(
            {
                "coverage": x - y,
                "gap": (x - 0.9).abs() - (y - 0.9).abs(),
                "shortfall": (0.9 - x).clip(lower=0) - (0.9 - y).clip(lower=0),
                "size": (a["size"] - b["size"]) / a.n,
            }
        )
        for key, part in changes.groupby(level=active.MATCH[:-1]):
            if set(part.index.get_level_values("seed")) != set(ac.SEEDS):
                raise ValueError("Missing splits")
            row = dict(
                zip(active.MATCH[:-1], key, strict=True),
                reference=ref,
                reference_labels=n,
            )
            for metric, col in part.items():
                row[metric + "_delta"] = col.mean()
                row[metric + "_p10"] = col.quantile(0.1)
                row[metric + "_p90"] = col.quantile(0.9)
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate():
    with threadpool_limits(limits=1, user_api="blas"):
        df = pd.DataFrame(trials())
    table = summarize(df)
    verify(table, pd.read_csv(semi.OUTPUT / "summary.csv"))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name, frame in (
        ("summary", table),
        ("paired", paired(df)),
        ("primary_splits", df[df.model == controls.PRIMARY]),
    ):
        frame.to_csv(
            OUTPUT / f"{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.14g",
        )
        print(name, len(frame), flush=True)


if __name__ == "__main__":
    evaluate()
