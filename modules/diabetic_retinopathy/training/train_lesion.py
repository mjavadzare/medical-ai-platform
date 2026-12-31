"""Fit and freeze specialist thresholds on source cross-fitted scores."""

import hashlib

import numpy as np
import torch
from scipy.special import expit
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.training import disagreement as dr
from modules.diabetic_retinopathy.training import dro_defer as dro
from modules.diabetic_retinopathy.training import lesion_mil as mil
from modules.diabetic_retinopathy.training import lesion_regions as data
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import risk_defer as risk
from modules.diabetic_retinopathy.training import risk_defer_oof as source
from modules.diabetic_retinopathy.training import severe_rescue as rescue
from modules.diabetic_retinopathy.training.train_grl import save_result

GRID = [None, *[i / 20 for i in range(1, 20)]]
CONFIG = {
    "model": mil.CONFIG,
    "grid": GRID,
    "budget": 20,
    "seeds": list(mv.SEEDS),
    "queues": ["constrained", "miss"],
    "max_overcall_delta": 0.02,
}
OUTPUT = data.OUTPUT
PATH = data.CACHE / "models.pt"


def archived():
    policy = oof.study.read(rescue.OUTPUT / "policy.json")
    if policy["config"] != rescue.CONFIG or policy["prior_sha256"] != dro.fingerprint():
        raise ValueError("Changed upstream rescue policy")
    return policy


def source_trials(outputs, policy):
    prior = oof.study.read(source.OUTPUT / "routers.json")["students"]["joint"]
    weights = prior["budgets"]["20"]["weights"]
    raw = source.inputs()[1][0].double().mean(1).numpy()
    trials = []
    for i, seed in enumerate(mv.SEEDS):
        for f in range(2):
            eyes, p = outputs["joint"][i, :, f, :2], outputs["joint"][i, :, f, 2]
            expert = outputs["dino"][i, :, f, 2]
            old = risk.score(
                risk.components(eyes, p, prior["models"][str(seed)]), weights
            )
            head = expit(dr.predict(raw[:, f], policy["head"]))
            miss = rescue.policies(
                eyes, p, head, old, policy["routers"][str(seed)], {}
            )["miss"][0]
            masks = {
                name: risk.refer(q, 20)
                for name, q in (("constrained", old), ("miss", miss))
            }
            trials.append((p, expert, masks))
    return trials


def review(student, expert, score, threshold):
    """Counterfactual expert answer, applied only inside a queue."""
    if (
        score.shape != (len(student),)
        or expert.shape != student.shape
        or not np.isfinite(score).all()
        or (score < 0).any()
        or (score > 1).any()
    ):
        raise ValueError("Invalid specialist scores")
    pred = expert.argmax(1)
    if threshold is not None:
        eligible = (student.argmax(1) < 3) & (pred < 3) & (score > threshold)
        pred[eligible] = 3 + (student[eligible, 3:] + expert[eligible, 3:]).argmax(1)
    return pred


def select(y, trials, scores, queue):
    if not (y >= 3).any() or not (y < 3).any() or not trials:
        raise ValueError("Both severity groups required")
    high = y >= 3
    rows = []
    for threshold in GRID:
        totals = np.zeros(4)
        for (p, expert, masks), score in zip(trials, scores, strict=True):
            pred = np.where(
                masks[queue], review(p, expert, score, threshold), p.argmax(1)
            )
            totals[:3] += risk.losses(y, pred).sum(0)
            totals[3] += ((pred == 0) & high).sum()
        rates = totals / len(trials) / [len(y), (~high).sum(), high.sum(), high.sum()]
        row = dict(
            zip(
                ("patient_cost", "overcall_rate", "severe_miss_rate", "severe_to_zero"),
                rates.tolist(),
                strict=True,
            )
        )
        row.update(
            threshold=threshold, feasible=rescue.feasible(row, rows[0] if rows else row)
        )
        rows.append(row)
    best = min(
        (r for r in rows if r["feasible"]),
        key=lambda r: (
            r["severe_miss_rate"],
            r["overcall_rate"],
            -(r["threshold"] or 1),
        ),
    )
    return {
        "baseline": rows[0],
        "selected": best,
        "feasible": sum(r["feasible"] for r in rows),
        "fixed": rows[10],
    }


def fingerprint():
    return {
        "region_bank": oof.study.read(OUTPUT / "regions.json")["sites"]["train"][
            "hashes"
        ],
        "rescue": hashlib.sha256(
            (rescue.OUTPUT / "policy.json").read_text(encoding="utf8").encode()
        ).hexdigest(),
        "source": oof.study.read(source.OUTPUT / "crossfit.json")["hashes"],
    }


def fit_seed(x, y, missed, name, seed, inputs):
    """Resume a completed source fit only for identical data and settings."""
    path = data.CACHE / f"{name}_{seed}.pt"
    key = (CONFIG, inputs, name, seed, oof.digest(missed))
    if path.exists():
        record = torch.load(path, weights_only=True, map_location="cpu")
        if record["key"] == key:
            held, state = record["held"], record["state"]
            checks = {k: oof.digest(v) for k, v in dict(state, held=held).items()}
            if record["checks"] != checks:
                raise ValueError("Damaged specialist checkpoint")
            return held, state
    held, model = mil.crossfit(x, y, missed, name, seed)
    state = model.state_dict()
    checks = {k: oof.digest(v) for k, v in dict(state, held=held).items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"key": key, "held": held, "state": state, "checks": checks}, tmp)
    tmp.replace(path)
    return held, state


def train():
    policy = archived()
    bank = data.load("train")
    _, grades, outputs = source.load()
    y = bank["grades"]
    np.testing.assert_array_equal(y.numpy(), grades)
    trials = source_trials(outputs, policy)
    inputs = fingerprint()
    models = {}
    arms = {}
    for name in mil.ARMS:
        x = mil.bags(bank, name)
        scores = []
        for i, seed in enumerate(mv.SEEDS):
            missed = mil.shared_misses(
                y,
                *[torch.from_numpy(outputs[k][i, :, :, 2]) for k in ("joint", "dino")],
            )
            held, state = fit_seed(x, y, missed, name, seed, inputs)
            scores.extend(held.T.numpy())
            models[name, seed] = state
            print(name, seed, "complete", flush=True)
        arms[name] = {
            q: select(grades.max(1), trials, scores, q) for q in CONFIG["queues"]
        }
    torch.save(models, PATH)
    report = {
        "config": CONFIG,
        "inputs": fingerprint(),
        "arms": arms,
        "models": {
            f"{name}_{seed}": {k: oof.digest(v) for k, v in state.items()}
            for (name, seed), state in models.items()
        },
    }
    save_result("training.json", report, directory=OUTPUT)
    load()


def load():
    report = oof.study.read(OUTPUT / "training.json")
    if report["config"] != CONFIG or report["inputs"] != fingerprint():
        raise ValueError("Changed training input")
    models = {}
    for (name, seed), state in torch.load(
        PATH, map_location="cpu", weights_only=True
    ).items():
        if report["models"][f"{name}_{seed}"] != {
            k: oof.digest(v) for k, v in state.items()
        }:
            raise ValueError("Changed specialist weights")
        model = mil.Specialist(name)
        model.load_state_dict(state)
        models[name, seed] = model.eval()
    return report, models


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        train()
