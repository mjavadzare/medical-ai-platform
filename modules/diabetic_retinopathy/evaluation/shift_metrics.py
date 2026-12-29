"""Within-patient field contrasts and descriptive grade-mix accounting."""

import numpy as np

from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm

MEASURES = ("zero_recall", "patient_error", "patient_cost")
ERROR = hm.OUTCOMES.index("patient_error")
COST = hm.OUTCOMES.index("patient_cost")


def rates(matrix):
    """Rows index reference grades and columns index patient decisions."""
    n = matrix.sum(1)
    if (
        matrix.shape != (5, 5)
        or (matrix < 0).any()
        or (n <= 0).any()
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Need all five reference grades")
    probabilities = matrix / n[:, None]
    error = 1 - probabilities.diagonal()
    cost = error + 4 * (np.arange(5) >= 3) * probabilities[:, :3].sum(1)
    return n / n.sum(), {"patient_error": error, "patient_cost": cost}


def decompose(both, one, external):
    p, base = rates(both)
    q, single = rates(one)
    r, target = rates(external)
    if not np.allclose(p, q):
        raise ValueError("Field ablation changed grade proportions")
    report = {}
    for key, original in base.items():
        a, b = single[key], target[key]
        terms = {
            "fields": p * (a - original),
            "mix": (r - p) * (a + b) / 2,
            "within_grade": (b - a) * (r + p) / 2,
        }
        total = r @ b - p @ original
        np.testing.assert_allclose(
            sum(x.sum() for x in terms.values()), total, atol=1e-12
        )
        report[key] = {
            "total": float(total),
            "components": {k: float(x.sum()) for k, x in terms.items()},
            "by_grade": {k: x.tolist() for k, x in terms.items()},
        }
    return report


def strata(y, rng, draws, *, observed_only=False):
    # Preserve original sample order for stable ties, including repeated patients.
    groups = [np.flatnonzero(y == k) for k in range(5)]
    if observed_only:
        groups = [g for g in groups if len(g)]
    if not groups or not all(map(len, groups)) or sum(map(len, groups)) != len(y):
        raise ValueError("Expected grades 0 to 4")
    return np.sort(
        np.concatenate([rng.choice(g, (draws, len(g))) for g in groups], axis=1), axis=1
    )


def trial(samples, y):
    score, a, b = (np.stack(items) for items in zip(*samples, strict=True))
    if score.shape != (5, len(y)) or not np.isfinite(score).all():
        raise ValueError("Unmatched scores")

    def terms(x):
        return np.stack(
            ((1 - x[:, :, ERROR]) * (y == 0), x[:, :, ERROR], x[:, :, COST]), axis=2
        )

    norm = np.array([(y == 0).sum(), len(y), len(y)])
    return score, terms(a), terms(b) - terms(a), norm


def estimate(inputs, ix):
    """Return draw by seed by outcome, with a new referral ranking for each draw."""
    scores, base, gain, norm = inputs
    n = scores.shape[1]
    order = np.argsort(scores[:, ix], axis=-1, kind="stable")
    sent = np.take_along_axis(
        np.broadcast_to(ix, order.shape), order[:, :, n * 4 // 5 :], axis=2
    )
    delta = gain[np.arange(len(scores))[:, None, None], sent].sum(2)
    return ((base[:, ix].sum(2) + delta) / norm).transpose(1, 0, 2)


def interval(point, draws):
    return {
        key: {
            "per_seed": point[:, i].tolist(),
            "delta": float(point[:, i].mean()),
            "ci95": np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
            "draws": len(draws),
        }
        for i, key in enumerate(MEASURES)
    }


def bootstrap(trials, labels, draws=2000):
    """Share patient indices across policies and fields. Targets are separate contrasts."""
    policies = ("patient", "direct")
    inputs = {
        site: {policy: trial(v[policy], labels[site]) for policy in policies}
        for site, v in trials.items()
    }
    targets = [name for name in inputs if name.startswith("eyepacs")]

    def contrasts(indices):
        result = {}
        for policy in policies:

            def get(site, policy=policy):
                return estimate(inputs[site][policy], indices[site])

            single = (get("field1") + get("field2")) / 2
            result[policy] = {"field_change": single - get("both")}
            for name in targets:
                result[policy][name] = get(name) - single
        return result

    point = contrasts({k: np.arange(len(y))[None] for k, y in labels.items()})
    rng = np.random.default_rng(42)
    blocks = []
    for offset in range(0, draws, 32):
        count = min(32, draws - offset)
        shared = strata(labels["both"], rng, count)
        indices = {
            name: strata(labels[name], rng, count) if name in targets else shared
            for name in inputs
        }
        blocks.append(contrasts(indices))
    return {
        policy: {
            k: interval(
                v[0], np.concatenate([block[policy][k].mean(1) for block in blocks])
            )
            for k, v in metrics.items()
        }
        for policy, metrics in point.items()
    }
