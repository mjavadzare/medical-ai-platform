"""Fit matched joint graders to clean and altered features from the same patient."""

import math
from functools import partial

import torch

from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import robust_data as banks
from modules.diabetic_retinopathy.training import train_hierarchy as history
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = "consistent"
ARMS = (*banks.FAMILIES, "mixture", PRIMARY)
CONFIG = {
    "version": 1,
    "arms": list(ARMS),
    "weight": 1.0,
    "optimizer": mv.CONFIG,
    "seeds": list(mv.SEEDS),
}


def select(aug, arm, epoch, indices):
    if arm in banks.FAMILIES:
        return aug[banks.FAMILIES.index(arm), indices]
    if arm not in ("mixture", PRIMARY):
        raise ValueError("Unknown training arm")
    # Offset the schedule by patient index, independently of minibatch order.
    return aug[(indices + epoch) % len(banks.FAMILIES), indices]


def js(a, b):
    log_a, log_b = a.log_softmax(-1), b.log_softmax(-1)
    middle = torch.logaddexp(log_a, log_b) - math.log(2)
    divergence = log_a.exp() * (log_a - middle) + log_b.exp() * (log_b - middle)
    return divergence.sum(-1).mean() / 2


def objective(pair, y, *, weight):
    clean, changed = pair
    loss = (mv.objective(clean, y) + mv.objective(changed, y)) / 2
    if weight:
        eyes = js(clean[0], changed[0])
        patient = js(clean[1], changed[1])
        loss = loss + weight * (eyes + patient) / 2
    return loss


def fit(x, aug, y, arm, seed, epochs=mv.CONFIG["epochs"]):
    if aug.shape != (len(banks.FAMILIES), *x.shape) or not torch.isfinite(aug).all():
        raise ValueError("Expected finite aligned feature banks")
    weight = CONFIG["weight"] if arm == PRIMARY else 0
    return mv.fit(
        x,
        y,
        "joint",
        seed,
        epochs,
        criterion=partial(objective, weight=weight),
        paired_batch=partial(select, aug, arm),
    )


def path(name, arm, seed):
    return banks.CACHE / f"{name}_{arm}_{seed}.pt"


def restore(features, name, arm, seed):
    saved = torch.load(path(name, arm, seed), map_location="cpu", weights_only=True)
    if saved["key"] != (CONFIG, features, name, arm, seed):
        raise ValueError("Wrong robust checkpoint")
    model = mv.Grader(len(saved["mean"]), "joint")
    model.load_state_dict(saved["state"])
    return model.eval(), saved["mean"], saved["scale"]


def fingerprint(model, mu, scale):
    return {
        "weights": history.fingerprint(model),
        "mean": oof.digest(mu),
        "scale": oof.digest(scale),
    }


def train():
    torch.set_num_threads(1)
    prior = oof.study.read(data.OUTPUT / "training.json")
    features = oof.study.read(banks.OUTPUT / "features.json")
    inputs = {}
    for name in data.ENCODERS:
        record, clean, aug, y = banks.load(name)
        if record != features:
            raise ValueError("Changed feature report")
        mu, scale = mv.normalize(clean)
        x = (clean - mu) / scale
        history.replay(record["audit"], name, x, y, mu, scale, prior)
        inputs[name] = (x, (aug - mu) / scale, y, mu, scale)
    runs = {}
    for name, (x, aug, y, mu, scale) in inputs.items():
        for arm in ARMS:
            for seed in mv.SEEDS:
                model = fit(x, aug, y, arm, seed)
                torch.save(
                    {
                        "key": (CONFIG, features, name, arm, seed),
                        "mean": mu,
                        "scale": scale,
                        "state": model.state_dict(),
                    },
                    path(name, arm, seed),
                )
                restored, m, s = restore(features, name, arm, seed)
                with torch.no_grad():
                    torch.testing.assert_close(
                        (restored(x), m, s), (model(x), mu, scale), atol=0, rtol=0
                    )
                    runs[f"{name}_{arm}_{seed}"] = fingerprint(restored, m, s)
            print(name, arm, flush=True)
    save_result(
        "training.json",
        {
            "config": CONFIG,
            "features": features,
            "replayed": len(inputs) * len(mv.SEEDS),
            "runs": runs,
        },
        directory=banks.OUTPUT,
    )


if __name__ == "__main__":
    train()
