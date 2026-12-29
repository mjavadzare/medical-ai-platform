"""Generate paired out-of-fold predictions for whole-patient referral."""

import torch
from sklearn.model_selection import StratifiedKFold

from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "disagreement"
CACHE = data.CACHE.parent / "disagreement"
K = 5
SPLIT_SEED = 42


def folds(y):
    if y.shape != (len(y), 2) or y.min() < 0 or y.max() > 4:
        raise ValueError("Expected paired eye grades")
    target = y.amax(1).numpy()
    split = StratifiedKFold(n_splits=K, shuffle=True, random_state=SPLIT_SEED)
    ids = torch.full((len(y),), -1)
    for i, (_, held) in enumerate(split.split(target, target)):
        ids[held] = i
    return ids


def crossfit(x, y, ids, seed):
    if (
        x.ndim != 4
        or x.shape[:3] != (len(y), 2, 2)
        or ids.shape != (len(y),)
        or not torch.equal(ids.unique(), torch.arange(K))
    ):
        raise ValueError("Expected five complete patient folds")
    out = torch.full((len(y), 3, 5), torch.nan, dtype=torch.float64)
    for i in range(K):
        train, held = ids != i, ids == i
        mu, scale = mv.normalize(x[train])
        model = mv.fit((x[train] - mu) / scale, y[train], "joint", seed)
        with torch.no_grad():
            e, p = model((x[held] - mu) / scale)
            out[held] = torch.cat([e, p[:, None]], dim=1).double().softmax(-1)
    if not torch.isfinite(out).all():
        raise ValueError("Missing out-of-fold predictions")
    return out


def metadata(audit, y):
    ids = folds(y)
    return {
        "audit": audit,
        "config": mv.CONFIG,
        "seeds": list(mv.SEEDS),
        "split_seed": SPLIT_SEED,
        "fold_hash": oof.digest(ids),
        "held_out": [data.counts(y[ids == i]) for i in range(K)],
    }


def load():
    audit, _, y = data.load(data.ENCODERS[0])
    record = oof.study.read(OUTPUT / "crossfit.json")
    if record["key"] != metadata(audit, y):
        raise ValueError("Stale patient folds")
    outputs = torch.load(CACHE / "crossfit.pt", map_location="cpu", weights_only=True)
    for name in data.ENCODERS:
        values = outputs[name]
        if (
            values.shape != (len(mv.SEEDS), len(y), 3, 5)
            or oof.digest(values) != record["hashes"][name]
        ):
            raise ValueError("Changed cross-fitted predictions")
    return record, y.numpy(), outputs


def generate():
    torch.set_num_threads(1)
    outputs = {}
    key = None
    for name in data.ENCODERS:
        audit, x, y = data.load(name)
        if key is not None and key != metadata(audit, y):
            raise ValueError("Mismatched encoder cohorts")
        key = metadata(audit, y)
        ids = folds(y)
        runs = []
        for seed in mv.SEEDS:
            runs.append(crossfit(x, y, ids, seed))
            print(name, seed, flush=True)
        outputs[name] = torch.stack(runs)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(outputs, CACHE / "crossfit.pt")
    save_result(
        "crossfit.json",
        {"key": key, "hashes": {name: oof.digest(t) for name, t in outputs.items()}},
        directory=OUTPUT,
    )
    load()


if __name__ == "__main__":
    generate()
