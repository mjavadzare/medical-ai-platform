"""Five-grade split conformal sets and two distinct risk-control objectives."""

import numpy as np
from scipy.stats import beta

COVERAGES = (80, 90, 95)
BUDGETS = (10, 20, 30)
SEVERE = (5, 10, 20)
RULES = ("confidence", "entropy", "learned")
SETS = ("lac", "aps", "ordinal", "mondrian")
DELTA = 0.05
GRID = 10


def scores(p):
    if (
        p.ndim != 2
        or p.shape[1] != 5
        or not len(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-7)
    ):
        raise ValueError("Invalid five-grade probabilities")
    # Strictly greater mass groups tied probabilities together.
    higher = p[:, None, :] > p[:, :, None]
    aps = (higher * p[:, None, :]).sum(2)
    left = np.cumsum(p, axis=1) - p
    right = np.cumsum(p[:, ::-1], axis=1)[:, ::-1] - p
    return {
        "lac": 1 - p,
        "aps": aps.clip(0, 1),
        "ordinal": np.maximum(left, right).clip(0, 1),
        "mondrian": 1 - p,
    }


def quantile(values, percent):
    if not 0 < percent < 100 or not np.isfinite(values).all():
        raise ValueError("Invalid conformal quantile")
    rank = ((len(values) + 1) * percent + 99) // 100
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else 1.0


def set_limits(p, y):
    result = {}
    for name, s in scores(p).items():
        true = s[np.arange(len(y)), y]
        result[name] = {
            str(c): (
                [quantile(true[y == g], c) for g in range(5)]
                if name == "mondrian"
                else quantile(true, c)
            )
            for c in COVERAGES
        }
    return result


def upper(errors, n, delta):
    if not (0 <= errors <= n and 0 < delta < 1):
        raise ValueError("Invalid binomial inputs")
    if n == 0:
        return None
    if errors == n:
        return 1.0
    return float(beta.isf(delta, errors + 1, n - errors))


def candidates(fit):
    if fit.ndim != 1 or not len(fit) or not np.isfinite(fit).all():
        raise ValueError("Invalid fit scores")
    ordered = np.sort(fit)
    return [float(ordered[len(fit) * i // GRID]) for i in range(1, GRID)] + [
        float(np.finfo(float).max)
    ]


def certify(fit, cal, wrong):
    return certify_grid(candidates(fit), cal, wrong)


def certify_grid(cuts, cal, wrong):
    """Re-evaluate a fixed source grid on a disjoint calibration sample."""
    if len(cuts) != GRID or not np.isfinite(cuts).all():
        raise ValueError("Unexpected candidate grid")
    if cal.shape != wrong.shape or not np.isfinite(cal).all() or wrong.dtype != bool:
        raise ValueError("Invalid calibration outcomes")
    rows = []
    for cut in cuts:
        keep = cal < cut
        n = int(keep.sum())
        errors = int(wrong[keep].sum())
        rows.append(
            {
                "cut": cut,
                "kept": n,
                "errors": errors,
                "upper": upper(errors, n, DELTA / (GRID * len(RULES))),
            }
        )
    chosen = {}
    for r in BUDGETS:
        valid = [
            i for i, row in enumerate(rows) if row["kept"] and row["upper"] <= r / 100
        ]
        chosen[str(r)] = max(valid, key=lambda i: rows[i]["kept"], default=None)
    return {"grid": rows, "chosen": chosen}


def retain(scores, record, budget):
    i = record["chosen"][str(budget)]
    if i is None:
        return np.zeros(len(scores), bool)
    return scores < record["grid"][i]["cut"]


def low_score(p):
    # High predictions can never cause a retained undercall.
    return np.where(p.argmax(1) < 3, p[:, 3:].sum(1), 2.0)


def severe_limits(p, y):
    s = np.sort(low_score(p)[y >= 3])
    limits = {}
    for r in SEVERE:
        rank = (len(s) + 1) * r // 100
        cut = float(s[rank - 1]) if rank else 0.0
        missed = int((s < cut).sum())
        limits[str(r)] = {
            "cut": cut,
            "n": len(s),
            "missed": missed,
            "corrected": (missed + 1) / (len(s) + 1),
            "fallback": rank == 0,
        }
    return limits


def retain_severe(p, cut):
    s = low_score(p)
    return (s == 2) | (s < cut)
