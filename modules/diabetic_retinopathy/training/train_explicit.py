"""Source-only mask learning, severity stacking and expert selection."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.training import explicit_data as data
from modules.diabetic_retinopathy.training import explicit_model as model
from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import multiview_data as mvdata
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_lesion as prior
from modules.diabetic_retinopathy.training.train_grl import save_result


def source_data():
    bank = regions.load("train")
    _, emb, y = mvdata.load("dinov3")
    if not torch.equal(y, bank["grades"]):
        raise ValueError("Changed DeepDRiD order")

    def stack(x):
        return x.transpose(1, 2).transpose(0, 1).flatten(0, 1)

    return stack(bank["x"][:, :, :, 1]), stack(emb), y


def crossfit(features, y, ids, name):
    out = np.full(len(y), np.nan)
    for fold in range(5):
        t = np.flatnonzero(ids != fold)
        v = np.flatnonzero(ids == fold)
        out[v] = model.classify(features, y, t, v, name)
    if not np.isfinite(out).all():
        raise ValueError("Missing source scores")
    return out


def provenance():
    return {
        "model": model.CONFIG,
        "masks": oof.study.read(data.OUTPUT / "masks.json"),
        "upstream": prior.fingerprint(),
        "selection": prior.CONFIG,
    }


def train():
    train, test = data.load("train"), data.load("test")
    x, emb, eyes = source_data()
    _, grades, forecasts = prior.source.load()
    np.testing.assert_array_equal(eyes.numpy(), grades)
    trials = prior.source_trials(forecasts, prior.archived())
    ids = np.tile(prior.source.split.folds(eyes).numpy(), 2)
    y = np.tile(grades.max(1), 2)
    scores = {k: [] for k in model.ARMS}
    ap = []
    hashes = {}
    for seed in prior.mv.SEEDS:
        net = model.fit_mask(train, seed)
        with torch.no_grad():
            prob = net(test["x"]).sigmoid().reshape(-1, 4).numpy()
        ap.append(
            average_precision_score(
                test["y"].reshape(-1, 4).numpy(), prob, average=None
            )
        )
        features = model.blocks(x, emb, net)
        for arm in model.ARMS:
            held = crossfit(features, y, ids, arm)
            scores[arm].extend(np.split(held, 2))
        state = net.state_dict()
        hashes[str(seed)] = {k: oof.digest(v) for k, v in state.items()}
        torch.save(state, data.CACHE / f"mask_{seed}.pt")
        print(seed, "complete", flush=True)
    arms = {
        k: {
            q: prior.select(grades.max(1), trials, s, q) for q in prior.CONFIG["queues"]
        }
        for k, s in scores.items()
    }
    metrics = {
        k: {
            "prevalence": float(test["y"][:, :, i].double().mean()),
            "ap": float(np.mean(ap, 0)[i]),
            "runs": np.array(ap)[:, i].tolist(),
        }
        for i, k in enumerate(data.LABELS)
    }
    save_result(
        "training.json",
        {
            "inputs": provenance(),
            "localization": metrics,
            "models": hashes,
            "arms": arms,
        },
        directory=data.OUTPUT,
    )


def load():
    report = oof.study.read(data.OUTPUT / "training.json")
    if report["inputs"] != provenance():
        raise ValueError("Changed training provenance")
    x, emb, eyes = source_data()
    trained = {}
    for seed in prior.mv.SEEDS:
        state = torch.load(
            data.CACHE / f"mask_{seed}.pt", weights_only=True, map_location="cpu"
        )
        if {k: oof.digest(v) for k, v in state.items()} != report["models"][str(seed)]:
            raise ValueError("Changed lesion model")
        net = model.RegionalUNet()
        net.load_state_dict(state)
        trained[seed] = (
            net.eval(),
            model.blocks(x, emb, net),
            np.tile(eyes.amax(1).numpy(), 2),
        )
    return report, trained


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        train()
