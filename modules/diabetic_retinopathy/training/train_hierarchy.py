"""Matched joint fits with supervised grade losses and consistency penalties."""

from functools import partial

import torch

from modules.diabetic_retinopathy.training import hierarchy as h
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "hierarchy"
CACHE = data.CACHE.parent / "hierarchy"


def criterion(outputs, y, *, arm):
    kind, weight = h.ARMS[arm]
    return mv.objective(outputs, y) + weight * h.penalty(*outputs, kind)


def fingerprint(model):
    return oof.digest(torch.cat([p.detach().flatten() for p in model.parameters()]))


def path(name, arm, seed):
    return CACHE / f"{name}_{arm}_{seed}.pt"


def identity(audit, name, arm, seed):
    return (1, audit, name, arm, h.ARMS[arm], seed, mv.CONFIG)


def restore(audit, name, arm, seed):
    saved = torch.load(path(name, arm, seed), map_location="cpu", weights_only=True)
    if saved["key"] != identity(audit, name, arm, seed):
        raise ValueError("Stale hierarchy model")
    model = mv.Grader(len(saved["mean"]), "joint")
    model.load_state_dict(saved["state"])
    return model.eval(), saved["mean"], saved["scale"]


def replay(audit, name, x, y, mu, scale, prior):
    if prior["config"] != mv.CONFIG or prior["audit"] != audit:
        raise ValueError("Changed multi-view data or configuration")
    for seed in mv.SEEDS:
        ref, m, s = mv.restore(name, "joint", seed, audit)
        if not torch.equal(m, mu) or not torch.equal(s, scale):
            raise ValueError("Changed training normalization")
        model = mv.fit(x, y, "joint", seed)
        expected = prior["runs"][f"{name}_joint_{seed}"]["weights"]
        if fingerprint(ref) != expected or fingerprint(model) != expected:
            raise ValueError("Baseline weights could not be reproduced")
    print(name, "matched", len(mv.SEEDS), "original heads", flush=True)


def train():
    torch.set_num_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    prior = oof.study.read(data.OUTPUT / "training.json")
    inputs = {}
    for name in data.ENCODERS:
        audit, raw, y = data.load(name)
        mu, scale = mv.normalize(raw)
        x = (raw - mu) / scale
        replay(audit, name, x, y, mu, scale, prior)
        inputs[name] = (x, y, mu, scale)
    records = {}
    for name, (x, y, mu, scale) in inputs.items():
        for arm in h.ARMS:
            loss = partial(criterion, arm=arm)
            for seed in mv.SEEDS:
                model = mv.fit(x, y, "joint", seed, criterion=loss)
                torch.save(
                    {
                        "state": model.state_dict(),
                        "mean": mu,
                        "scale": scale,
                        "key": identity(audit, name, arm, seed),
                    },
                    path(name, arm, seed),
                )
                loaded, m, s = restore(audit, name, arm, seed)
                with torch.no_grad():
                    outputs = model(x)
                    torch.testing.assert_close(
                        (loaded(x), m, s), (outputs, mu, scale), rtol=0, atol=0
                    )
                    records[f"{name}_{arm}_{seed}"] = {
                        "weights": fingerprint(loaded),
                        "supervised": float(mv.objective(outputs, y)),
                        "penalty": float(h.penalty(*outputs, h.ARMS[arm][0])),
                    }
            print(name, arm, flush=True)
    save_result(
        "training.json",
        {
            "config": mv.CONFIG,
            "arms": h.ARMS,
            "audit": audit,
            "replayed": len(mv.SEEDS) * len(inputs),
            "runs": records,
        },
        directory=OUTPUT,
    )


if __name__ == "__main__":
    train()
