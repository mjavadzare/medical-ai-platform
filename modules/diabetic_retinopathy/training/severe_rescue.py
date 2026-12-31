"""Learn severe-case rescue and referral priority from source patients alone."""

from itertools import product

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import dro_defer as dro
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training import risk_defer_oof as source
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = source.OUTPUT.parent / "severe_rescue"
CONFIG = {
    "capacity": 20,
    "max_extra_overcall": 0.02,
    "weights": [0, 0.25, 0.5, 0.75, 1],
    "thresholds": [None, 0.9, 0.8, 0.65, 0.5],
    "head_C": 0.01,
    "risk_C": 0.05,
    "ridge": dr.ALPHA,
    "seeds": list(mv.SEEDS),
}


def binary(x, target, c):
    if not len(target):
        raise ValueError("Missing training group")
    if target.min() == target.max():
        return {
            "weights": [0.0] * x.shape[1],
            "bias": float(
                np.log((target.sum() + 0.5) / (len(target) - target.sum() + 0.5))
            ),
        }
    scale = StandardScaler()
    z = scale.fit_transform(x)
    model = LogisticRegression(C=c, max_iter=1000).fit(z, target)
    w = model.coef_[0] / scale.scale_
    return {"weights": w.tolist(), "bias": float(model.intercept_[0] - scale.mean_ @ w)}


def crossfit(ids, fit, predict):
    """Never split a patient's two field simulations between train and holdout."""
    if not np.array_equal(np.unique(ids), np.arange(source.split.K)):
        raise ValueError("Missing patient folds")
    chunks = []
    order = []
    for fold in range(source.split.K):
        test = np.flatnonzero(ids == fold)
        chunks.append(predict(fit(np.flatnonzero(ids != fold)), test))
        order.extend(test)
    return np.concatenate(chunks)[np.argsort(order)], fit(np.arange(len(ids)))


def features(eyes, p, head):
    return np.column_stack((dr.features(eyes, p)["full"], head, head - p[:, 3:].sum(1)))


def fit_router(x, low, severe, expert_high):
    # Expected reduction in severe misses can be negative for high Atto calls.
    gain = severe.astype(float) * (low.astype(int) - (~expert_high).astype(int))
    return {
        "severity": [binary(x[g], severe[g], CONFIG["risk_C"]) for g in (low, ~low)],
        "cross": binary(x, low == expert_high, CONFIG["risk_C"]),
        "gain": dr.fit(x, gain),
    }


def components(x, low, model):
    q = np.where(low, *[expit(dr.predict(x, m)) for m in model["severity"]])
    crossing = expit(dr.predict(x, model["cross"]))
    signed = np.where(low, 1, -1) * q * crossing
    return np.column_stack(
        (q * low, crossing, 0.5 * (dr.predict(x, model["gain"]) + signed))
    )


def plan(p, old, parts, scales, weight, threshold):
    """Return priority and the provisional grade if the patient is retained."""
    if weight not in CONFIG["weights"] or threshold not in (*CONFIG["thresholds"], 0.2):
        raise ValueError("Unknown rescue configuration")
    pred = p.argmax(1)
    if threshold is not None:
        promote = (pred < 3) & (parts[:, 0] >= threshold)
        pred[promote] = 3 + p[promote, 3:].argmax(1)
    score = (
        old
        if weight == 0
        else (1 - weight) * old / scales[0] + weight * parts[:, 2] / scales[1]
    )
    return score, pred


def policies(eyes, p, head, old, model, choices):
    low = p.argmax(1) < 3
    parts = components(features(eyes, p, head), low, model)
    result = {
        k: (v, p.argmax(1))
        for k, v in zip(
            ("head", "miss", "disagreement", "benefit"),
            (np.where(low, head, -head), *parts.T),
            strict=True,
        )
    }
    for name, choice in choices.items():
        result[name] = plan(
            p, old, parts, model["scales"], choice["weight"], choice["threshold"]
        )
    return result


def source_seed(students, experts, y, ids, head, prior, weights):
    eyes, p = (
        np.vstack([students[:, i] for i in range(2)])[:, :2],
        np.vstack([students[:, i, 2] for i in range(2)]),
    )
    specialist = np.concatenate([experts[:, i, 2].argmax(1) for i in range(2)])
    low = p.argmax(1) < 3
    x = features(eyes, p, head)
    severity = np.tile(y >= 3, 2)
    parts, model = crossfit(
        ids,
        lambda t: fit_router(x[t], low[t], severity[t], specialist[t] >= 3),
        lambda m, t: components(x[t], low[t], m),
    )
    old = risk.score(risk.components(eyes, p, prior), weights)
    scales = [max(float(v.std()), 1e-10) for v in (old, parts[:, 2])]
    model["scales"] = scales
    trials = [
        (p[t], old[t], parts[t], scales, specialist[t])
        for t in np.split(np.arange(len(p)), 2)
    ]
    return trials, model


def feasible(r, base):
    return (
        r["patient_cost"] <= base["patient_cost"]
        and r["severe_to_zero"] <= base["severe_to_zero"]
        and r["overcall_rate"]
        <= base["overcall_rate"] + CONFIG["max_extra_overcall"] + 1e-12
    )


def select(y, trials):
    high = y >= 3
    if not high.any() or high.all() or not trials:
        raise ValueError("Missing severity bands or trials")
    rows = []
    for weight, threshold in product(CONFIG["weights"], CONFIG["thresholds"]):
        sums = np.zeros(4)
        for p, old, parts, scales, expert in trials:
            score, pred = plan(p, old, parts, scales, weight, threshold)
            pred = np.where(risk.refer(score, CONFIG["capacity"]), expert, pred)
            sums[:3] += risk.losses(y, pred).sum(0)
            sums[3] += ((pred == 0) & high).sum()
        rates = sums / len(trials) / [len(y), (~high).sum(), high.sum(), high.sum()]
        row = dict(
            zip(
                ("patient_cost", "overcall_rate", "severe_miss_rate", "severe_to_zero"),
                rates.tolist(),
                strict=True,
            )
        )
        row.update(
            weight=weight,
            threshold=threshold,
            feasible=feasible(row, rows[0] if rows else row),
        )
        rows.append(row)

    def best(candidates):
        return min(
            (v for v in candidates if v["feasible"]),
            key=lambda r: (
                r["severe_miss_rate"],
                r["patient_cost"],
                r["overcall_rate"],
                r["weight"],
                -(r["threshold"] or 1),
            ),
        )

    return {
        "selected": best(rows),
        "routing_only": best(r for r in rows if r["threshold"] is None),
        "promotion_only": best(r for r in rows if r["weight"] == 0),
    }, rows


def train():
    meta, grades, outputs = source.load()
    old = oof.study.read(source.OUTPUT / "routers.json")
    if old["source"] != meta or old["config"] != risk.CONFIG:
        raise ValueError("Changed source routers")
    prior = old["students"]["joint"]
    baseline = prior["budgets"]["20"]
    raw, _, _, _, labels, folds = source.inputs()[1]
    np.testing.assert_array_equal(grades, labels.numpy())
    y = grades.max(1)
    ids = np.tile(folds.numpy(), 2)
    x = raw.double().mean(1).transpose(0, 1).flatten(0, 1).numpy()
    severe = np.tile(y >= 3, 2)
    head, model = crossfit(
        ids,
        lambda t: binary(x[t], severe[t], CONFIG["head_C"]),
        lambda m, t: expit(dr.predict(x[t], m)),
    )
    trials = []
    routers = {}
    for i, seed in enumerate(mv.SEEDS):
        samples, routers[str(seed)] = source_seed(
            outputs["joint"][i],
            outputs["dino"][i],
            y,
            ids,
            head,
            prior["models"][str(seed)],
            baseline["weights"],
        )
        trials.extend(samples)
    choices, grid = select(y, trials)
    np.testing.assert_allclose(
        [grid[0][k] for k in ("patient_cost", "overcall_rate", "severe_miss_rate")],
        baseline["selected"],
        atol=1e-12,
    )
    save_result(
        "policy.json",
        {
            "config": CONFIG,
            "counts": np.bincount(y, minlength=5).tolist(),
            "prior_sha256": dro.fingerprint(),
            "head": model,
            "routers": routers,
            "choices": choices,
            "grid": grid,
        },
        directory=OUTPUT,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        train()
