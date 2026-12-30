"""Nested source predictions for learning whole-patient referral."""

import torch

from modules.diabetic_retinopathy.training import defer_oof as split
from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import encoder_specific as prior
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, risk_kd
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = risk_kd.OUTPUT.parent / "risk_defer"
CACHE = risk_kd.CACHE.parent / "risk_defer"
STUDENTS = (kd.PRIMARY, risk_kd.PRIMARY)
NAMES = (*STUDENTS, "dino")


def inputs():
    key, x, aug, y = kd.teacher.inputs("convnextv2")
    other, big, variants, labels = kd.teacher.inputs("dinov3")
    if key != other or not torch.equal(y, labels):
        raise ValueError("Unaligned training patients")
    source, logits = kd.teacher.load(key, len(y))
    ids = split.folds(y)
    inner = [oof.digest(split.folds(y[ids != i])) for i in range(split.K)]
    return (
        {"teacher": source, "config": risk_kd.CONFIG, "inner_folds": inner},
        (x, aug, big, variants, y, ids),
        logits,
    )


@torch.no_grad()
def single(model, x):
    # Each field produces a separate bilateral single-field simulation.
    batch = x.transpose(1, 2).reshape(-1, 2, 1, x.shape[-1]).repeat(1, 1, 2, 1)
    eyes, p = model(batch)
    return (
        torch.cat([eyes, p[:, None]], 1).double().softmax(-1).reshape(len(x), 2, 3, 5)
    )


def predict_fold(x, aug, big, variants, y, ids, fold, seed, epochs=mv.CONFIG["epochs"]):
    if (
        ids.shape != (len(y),)
        or not torch.equal(ids.unique(), torch.arange(split.K))
        or fold not in range(split.K)
    ):
        raise ValueError("Expected five complete outer folds")
    held = ids == fold
    train = ~held
    labels = y[train]
    inner = split.folds(labels)
    targets = kd.teacher.crossfit(
        big[train], variants[:, train], labels, inner, seed, epochs
    )
    features = torch.cat((big[None, train], variants[:, train])).mean((0, 2, 3))
    mu, scale = mv.normalize(big[train])
    teacher = prior.fit(
        (big[train] - mu) / scale,
        (variants[:, train] - mu) / scale,
        labels,
        "filter",
        seed,
        epochs,
    )
    with torch.no_grad():
        raw = torch.cat((big[None, held], variants[:, held]))
        eyes, p = teacher(((raw - mu) / scale).flatten(0, 1))
        replay = (
            torch.cat((eyes, p[:, None]), 1).reshape(len(raw), -1, 3, 5).transpose(0, 1)
        )
        outputs = {"dino": single(teacher, (big[held] - mu) / scale)}
    mu, scale = mv.normalize(x[train])
    clean, changed = (x[train] - mu) / scale, (aug[:, train] - mu) / scale
    args = (clean, changed, labels, targets, features, kd.PRIMARY, seed, epochs)
    combined = kd.fit(*args)
    penalty = risk_kd.Constraint(clean, changed, labels, combined, risk_kd.PRIMARY)
    joint = kd.fit(*args, constraint=penalty)
    for name, model in zip(STUDENTS, (combined, joint), strict=True):
        outputs[name] = single(model, (x[held] - mu) / scale)
    return replay, outputs


def verify(outputs, n):
    if set(outputs) != set(NAMES):
        raise ValueError("Missing source models")
    for t in outputs.values():
        if (
            t.shape != (len(mv.SEEDS), n, 2, 3, 5)
            or not t.isfinite().all()
            or t.min() < 0
            or not torch.allclose(
                t.sum(-1), torch.ones_like(t[..., 0]), atol=1e-10, rtol=0
            )
        ):
            raise ValueError("Incomplete source predictions")
    return {k: oof.digest(v) for k, v in outputs.items()}


def load():
    report = oof.study.read(OUTPUT / "crossfit.json")
    key, (_, _, _, _, y, _), _ = inputs()
    outputs = torch.load(CACHE / "crossfit.pt", weights_only=True, map_location="cpu")
    if key != report["key"] or verify(outputs, len(y)) != report["hashes"]:
        raise ValueError("Changed cross-fit data")
    return report, y.numpy(), {k: v.numpy() for k, v in outputs.items()}


def generate():
    key, args, logits = inputs()
    y, ids = args[-2:]
    outputs = {
        k: torch.full((len(mv.SEEDS), len(y), 2, 3, 5), torch.nan, dtype=torch.float64)
        for k in NAMES
    }
    for j, seed in enumerate(mv.SEEDS):
        for fold in range(split.K):
            replay, preds = predict_fold(*args, fold, seed)
            held = ids == fold
            torch.testing.assert_close(replay, logits[j, held], atol=0, rtol=0)
            for k, values in outputs.items():
                values[j, held] = preds[k]
            print("Replayed seed and fold", seed, fold, flush=True)
    hashes = verify(outputs, len(y))
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save(outputs, CACHE / "crossfit.pt")
    fits = len(mv.SEEDS) * split.K
    save_result(
        "crossfit.json",
        {
            "key": key,
            "hashes": hashes,
            "outer_replays": fits,
            "inner_teachers": fits * split.K,
            "students": fits * len(STUDENTS),
        },
        directory=OUTPUT,
    )
    load()


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate()
