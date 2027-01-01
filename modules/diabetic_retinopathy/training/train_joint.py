"""Patient-level cross-fitting and source-only cutoff selection for joint fusion."""

from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.training import joint_fusion as model
from modules.diabetic_retinopathy.training import joint_views as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_counterfactual as previous
from modules.diabetic_retinopathy.training import train_lesion as prior
from modules.diabetic_retinopathy.training.train_grl import save_result


def field_major(x):
    return x.transpose(1, 2).transpose(0, 1).flatten(0, 1).contiguous().float()


def provenance():
    return {
        "settings": model.CONFIG,
        "views": data.CONFIG,
        "train": oof.study.read(data.OUTPUT / "views.json")["sites"]["train"],
        "initial": oof.study.read(data.cf.OUTPUT / "training.json")["models"],
        "prior": previous.provenance(),
    }


def restore(path, key):
    entry = torch.load(path, map_location="cpu", weights_only=True)
    tensors = dict(entry["state"], held=entry["held"])
    if (
        entry["key"] != key
        or {k: oof.digest(v) for k, v in tensors.items()} != entry["hashes"]
    ):
        raise ValueError("Changed joint model or training inputs")
    net = model.Fusion(key[1])
    net.load_state_dict(entry["state"])
    return net.eval(), entry["held"], entry["hashes"]


def crossfit(key, inputs, y, ids, initial, masks):
    _, arm, seed = key
    path = data.CACHE / f"{arm}_{seed}.pt"
    if not path.exists():
        if not torch.equal(*ids.chunk(2)) or ids.unique().tolist() != list(range(5)):
            raise ValueError("Invalid patient folds")
        held = torch.full((len(y),), torch.nan)
        for fold in range(5):
            train = torch.where(ids != fold)[0]
            test = ids == fold
            net = model.fit(arm, seed, inputs, y, train, initial, masks)
            held[test] = torch.from_numpy(
                model.predict(net, inputs[0][test], inputs[1][test])["probability"]
            )
        if not held.isfinite().all():
            raise ValueError("Missing held-out scores")
        net = model.fit(arm, seed, inputs, y, torch.arange(len(y)), initial, masks)
        state = net.state_dict()
        hashes = {k: oof.digest(v) for k, v in dict(state, held=held).items()}
        tmp = path.with_suffix(".tmp")
        torch.save({"state": state, "held": held, "hashes": hashes, "key": key}, tmp)
        tmp.replace(path)
    return restore(path, key)


def train():
    views = data.load("train")
    x, emb, eyes = previous.old.source_data()
    inputs = (
        x.float(),
        emb.float(),
        field_major(views["local"]),
        field_major(views["global"]),
    )
    y = eyes.amax(1).repeat(2)
    ids = prior.source.split.folds(eyes).repeat(2)
    masks = data.cf.masks.load("train")
    test = data.cf.load("test")
    _, grades, forecasts = prior.source.load()
    np.testing.assert_array_equal(eyes.numpy(), grades)
    trials = prior.source_trials(forecasts, prior.archived())
    _, base = previous.load()
    scores, metrics, hashes = defaultdict(list), defaultdict(list), {}
    settings = provenance()
    for seed in prior.mv.SEEDS:
        initial = base["consistent", seed][0].state_dict()
        for arm in model.ARMS:
            net, held, digests = crossfit(
                (settings, arm, seed), inputs, y, ids, initial, masks
            )
            scores[arm].extend(np.split(held.numpy(), 2))
            metrics[arm].append(previous.stress(net.segment, test))
            hashes[f"{arm}_{seed}"] = digests
            print(seed, arm, "complete", flush=True)
    arms = {
        k: {
            q: prior.select(grades.max(1), trials, s, q) for q in prior.CONFIG["queues"]
        }
        for k, s in scores.items()
    }
    save_result(
        "training.json",
        {"inputs": settings, "stress": metrics, "models": hashes, "arms": arms},
        directory=data.OUTPUT,
    )


def load():
    report = oof.study.read(data.OUTPUT / "training.json")
    settings = provenance()
    if report["inputs"] != settings:
        raise ValueError("Changed training inputs")
    nets = {}
    for seed in prior.mv.SEEDS:
        for arm in model.ARMS:
            name = f"{arm}_{seed}"
            net, _, hashes = restore(data.CACHE / (name + ".pt"), (settings, arm, seed))
            if hashes != report["models"][name]:
                raise ValueError("Changed trained model")
            nets[arm, seed] = net
    return report, nets


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        train()
