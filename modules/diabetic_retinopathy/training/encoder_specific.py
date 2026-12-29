"""Matched schedule ablations using the locked DeepDRiD feature banks."""

from functools import partial

import torch

from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import robust_data as banks
from modules.diabetic_retinopathy.training import train_robust as prior
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = banks.OUTPUT.parent / "encoder_specific"
CACHE = banks.CACHE.parent / "encoder_specific"
CYCLES = {
    "frame": ["geometry", "geometry", "resolution"],
    "filter": ["interpolation", "interpolation", "resolution"],
}
CONFIG = {
    "cycles": CYCLES,
    "weight": 0.0,
    "optimizer": mv.CONFIG,
    "seeds": list(mv.SEEDS),
}


def select(aug, schedule, epoch, indices):
    cycle = torch.tensor([banks.FAMILIES.index(k) for k in CYCLES[schedule]])
    return aug[cycle[(indices + epoch) % len(cycle)], indices]


def fit(x, aug, y, schedule, seed, epochs=mv.CONFIG["epochs"]):
    if aug.shape != (len(banks.FAMILIES), *x.shape) or not torch.isfinite(aug).all():
        raise ValueError("Invalid aligned feature banks")
    return mv.fit(
        x,
        y,
        "joint",
        seed,
        epochs,
        criterion=partial(prior.objective, weight=CONFIG["weight"]),
        paired_batch=partial(select, aug, schedule),
    )


def load():
    report = oof.study.read(OUTPUT / "training.json")
    baseline = oof.study.read(banks.OUTPUT / "training.json")
    if report["config"] != CONFIG or report["features"] != baseline["features"]:
        raise ValueError("Stale training record")
    models = {}
    for name in data.ENCODERS:
        for schedule in CYCLES:
            for seed in mv.SEEDS:
                key = f"{name}_{schedule}_{seed}"
                state = torch.load(
                    CACHE / (key + ".pt"), weights_only=True, map_location="cpu"
                )
                model = mv.Grader(len(state["mean"]), "joint")
                model.load_state_dict(state["weights"])
                triple = model.eval(), state["mean"], state["scale"]
                if prior.fingerprint(*triple) != report["runs"][key]:
                    raise ValueError("Unexpected grader")
                models[schedule, seed, name] = triple
    return models


def train():
    CACHE.mkdir(parents=True, exist_ok=True)
    baseline = oof.study.read(banks.OUTPUT / "training.json")
    runs = {}
    for name in data.ENCODERS:
        record, clean, aug, y = banks.load(name)
        if record != baseline["features"] or baseline["config"] != prior.CONFIG:
            raise ValueError("Changed training inputs")
        mu, scale = mv.normalize(clean)
        x = (clean - mu) / scale
        aug = (aug - mu) / scale
        for schedule in CYCLES:
            for seed in mv.SEEDS:
                model = fit(x, aug, y, schedule, seed)
                key = f"{name}_{schedule}_{seed}"
                runs[key] = prior.fingerprint(model, mu, scale)
                torch.save(
                    {"weights": model.state_dict(), "mean": mu, "scale": scale},
                    CACHE / (key + ".pt"),
                )
            print(name, schedule, flush=True)
    save_result(
        "training.json",
        {"config": CONFIG, "features": baseline["features"], "runs": runs},
        directory=OUTPUT,
    )
    load()


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
