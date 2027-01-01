"""Learn lesion occupancy on aligned pairs and freeze DeepDRiD fusion cutoffs."""

from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from modules.diabetic_retinopathy.training import counterfactual_data as data
from modules.diabetic_retinopathy.training import explicit_model as model
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_explicit as old
from modules.diabetic_retinopathy.training import train_lesion as prior
from modules.diabetic_retinopathy.training.train_grl import save_result

ARMS = ("augment", "guarded", "consistent")
CONFIG = {
    "arms": list(ARMS),
    "weight": 4.0,
    "views": data.CONFIG,
    "optimizer": model.CONFIG,
}


def consistency(a, b, y):
    """Give occupied tiles half the weight regardless of lesion prevalence."""
    diff = (a.sigmoid() - b.sigmoid()).square()
    valid = y.bool()
    if not valid.any() or valid.all():
        raise ValueError("Both tile states required")
    return 0.5 * (diff[valid].mean() + diff[~valid].mean())


def fit(bank, name, seed, epochs=model.CONFIG["epochs"]):
    if name not in ARMS:
        raise ValueError("Unexpected training arm")
    torch.manual_seed(seed)
    x = bank["x"]
    y = bank["y"].float()
    views = bank["views"] if name == "augment" else bank["guarded"]
    net = model.RegionalUNet()
    net.mu.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1)).clamp_min(1e-5))
    opt = torch.optim.AdamW(net.parameters(), lr=model.CONFIG["lr"])
    freq = y.mean((0, 1))
    if not ((freq > 0) & (freq < 1)).all():
        raise ValueError("Missing lesion class")
    weights = ((1 - freq) / freq).sqrt()
    for i in range(epochs):
        view = views[:, i % len(data.VIEWS)]
        logits = net(torch.cat([x, view]))
        loss = F.binary_cross_entropy_with_logits(
            logits, torch.cat([y, y]), pos_weight=weights
        )
        if name == "consistent":
            loss = loss + CONFIG["weight"] * consistency(*logits.chunk(2), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def stress(net, test):
    labels = test["y"].numpy().reshape(-1, 4)
    base = net(test["x"]).sigmoid().numpy().reshape(-1, 4)
    result = {}
    for name, x in zip(
        ("clean", *data.VIEWS, "compound"),
        (test["x"], *test["views"].unbind(1)),
        strict=True,
    ):
        p = net(x).sigmoid().numpy().reshape(-1, 4)
        ap = average_precision_score(labels, p, average=None)
        result[name] = {
            "ap": ap.tolist(),
            "macro_ap": float(ap.mean()),
            "positive_drift": float(np.abs(base - p)[labels].mean()),
            "negative_drift": float(np.abs(base - p)[~labels].mean()),
        }
    return result


def provenance():
    report = oof.study.read(data.OUTPUT / "views.json")
    return {
        "config": CONFIG,
        "banks": {k: report["banks"][k]["hashes"] for k in ("train", "test")},
        "prior": old.provenance(),
    }


def train():
    train, test = data.load("train"), data.load("test")
    x, emb, eyes = old.source_data()
    _, grades, forecasts = prior.source.load()
    np.testing.assert_array_equal(eyes.numpy(), grades)
    trials = prior.source_trials(forecasts, prior.archived())
    ids = np.tile(prior.source.split.folds(eyes).numpy(), 2)
    y = np.tile(grades.max(1), 2)
    scores = defaultdict(list)
    metrics = defaultdict(list)
    hashes = {}
    original, baseline = old.load()
    for seed in prior.mv.SEEDS:
        metrics["fusion"].append(stress(baseline[seed][0], test))
        for arm in ARMS:
            net = fit(train, arm, seed)
            features = model.blocks(x, emb, net)
            scores[arm].extend(np.split(old.crossfit(features, y, ids, "fusion"), 2))
            metrics[arm].append(stress(net, test))
            key = f"{arm}_{seed}"
            state = net.state_dict()
            hashes[key] = {k: oof.digest(v) for k, v in state.items()}
            torch.save(state, data.CACHE / (key + ".pt"))
        print(seed, "complete", flush=True)
    np.testing.assert_allclose(
        np.mean([row["clean"]["ap"] for row in metrics["fusion"]], axis=0),
        [original["localization"][k]["ap"] for k in data.masks.LABELS],
        atol=1e-7,
    )
    arms = {
        k: {
            q: prior.select(grades.max(1), trials, s, q) for q in prior.CONFIG["queues"]
        }
        for k, s in scores.items()
    }
    save_result(
        "training.json",
        {"inputs": provenance(), "stress": metrics, "models": hashes, "arms": arms},
        directory=data.OUTPUT,
    )


def load():
    report = oof.study.read(data.OUTPUT / "training.json")
    if report["inputs"] != provenance():
        raise ValueError("Changed counterfactual input")
    x, emb, eyes = old.source_data()
    trained = {}
    for seed in prior.mv.SEEDS:
        for arm in ARMS:
            key = f"{arm}_{seed}"
            state = torch.load(
                data.CACHE / (key + ".pt"), weights_only=True, map_location="cpu"
            )
            if {k: oof.digest(v) for k, v in state.items()} != report["models"][key]:
                raise ValueError("Changed counterfactual model")
            net = model.RegionalUNet()
            net.load_state_dict(state)
            trained[arm, seed] = (
                net.eval(),
                model.blocks(x, emb, net),
                np.tile(eyes.amax(1).numpy(), 2),
            )
    return report, trained


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        train()
