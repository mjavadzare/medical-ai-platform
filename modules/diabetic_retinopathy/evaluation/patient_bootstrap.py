"""Paired inference for fixed-capacity referral on four-view patients."""

import numpy as np

PAIRS = (("gain_5", "soft"), ("direct_cost", "soft"), ("direct_cost", "gain_5"))


def clusters(patients):
    if patients.ndim != 1 or len(patients) < 8:
        raise ValueError("Need at least two patients")
    unique, counts = np.unique(patients, return_counts=True)
    if not (counts == 4).all():
        raise ValueError("Expected all four views per patient")
    return np.argsort(patients, kind="stable").reshape(len(unique), 4)


def compare(patients, scores, excess, draws=2000):
    """The teacher cost cancels across policies using the same predictions."""
    groups = clusters(patients)
    n = len(patients)
    if draws < 1 or excess.shape != (5, n) or not np.isfinite(excess).all():
        raise ValueError("Expected five matched seeds")
    for name in {key for pair in PAIRS for key in pair}:
        if scores[name].shape != excess.shape or not np.isfinite(scores[name]).all():
            raise ValueError("Invalid routing scores")

    def changes(ix):
        costs = {}
        for name in ("soft", "gain_5", "direct_cost"):
            order = np.argsort(scores[name][:, ix], axis=-1, kind="stable")
            kept = order[..., : n * 4 // 5]
            costs[name] = np.take_along_axis(excess[:, ix], kept, axis=-1).sum(-1) / n
        return np.stack([costs[a] - costs[b] for a, b in PAIRS])

    point = changes(np.arange(n))
    rng = np.random.default_rng(42)
    boot = []
    for start in range(0, draws, 50):
        count = min(50, draws - start)
        sample = rng.integers(len(groups), size=(count, len(groups)))
        # Preserve original file order at tied scores, including repeated patients.
        ix = np.sort(groups[sample].reshape(count, n), axis=1)
        boot.append(changes(ix).mean(axis=1))
    intervals = np.quantile(np.concatenate(boot, axis=1), [0.025, 0.975], axis=1)
    return {
        f"{a}_minus_{b}": {
            "per_seed": point[i].tolist(),
            "delta": float(point[i].mean()),
            "ci95": intervals[:, i].tolist(),
            "draws": draws,
            "patients": len(groups),
        }
        for i, (a, b) in enumerate(PAIRS)
    }
