"""Generate held-out teacher distributions across four imaging conditions."""

import torch

from modules.diabetic_retinopathy.training import defer_oof as folds
from modules.diabetic_retinopathy.training import encoder_specific as prior
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, robust_data
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = prior.OUTPUT.parent / "domain_kd"
CACHE = prior.CACHE.parent / "domain_kd"
VIEWS = ["clean", *robust_data.FAMILIES]


def inputs(name):
    meta, x, aug, y = robust_data.load(name)
    record = oof.study.read(prior.OUTPUT / "training.json")
    if record["features"] != meta or prior.CONFIG != record["config"]:
        raise ValueError("Encoder-specific training provenance changed")
    key = folds.metadata(meta["audit"], y)
    if key != oof.study.read(folds.OUTPUT / "crossfit.json")["key"]:
        raise ValueError("Patient partition changed")
    return (
        {
            "folds": key,
            "views": VIEWS,
            "features": meta["features"],
            "config": prior.CONFIG,
        },
        x,
        aug,
        y,
    )


def crossfit(x, aug, y, ids, seed, epochs=mv.CONFIG["epochs"]):
    n = len(y)
    if (
        ids.shape != (n,)
        or not torch.equal(ids.unique(), torch.arange(folds.K))
        or x.shape[:3] != (n, 2, 2)
        or aug.shape != (len(VIEWS) - 1, *x.shape)
    ):
        raise ValueError("Expected aligned patients and complete folds")
    logits = torch.full((n, len(VIEWS), 3, 5), torch.nan)
    for fold in range(folds.K):
        train, held = ids != fold, ids == fold
        mu, scale = mv.normalize(x[train])
        model = prior.fit(
            (x[train] - mu) / scale,
            (aug[:, train] - mu) / scale,
            y[train],
            "filter",
            seed,
            epochs,
        )
        with torch.no_grad():
            raw = torch.cat((x[held].unsqueeze(0), aug[:, held]), 0)
            eye, patient = model(((raw - mu) / scale).flatten(0, 1))
            z = torch.cat((eye, patient[:, None]), 1)
            logits[held] = z.view(len(VIEWS), -1, 3, 5).transpose(0, 1)
    if not logits.isfinite().all():
        raise ValueError("Missing held-out logits")
    return logits


def load(key, n):
    report = oof.study.read(OUTPUT / "teacher.json")
    z = torch.load(CACHE / "teacher.pt", map_location="cpu", weights_only=True)
    if (
        key != report["key"]
        or z.shape != (len(mv.SEEDS), n, len(VIEWS), 3, 5)
        or not z.isfinite().all()
        or oof.digest(z) != report["logits"]
    ):
        raise ValueError("Stale cross-fitted teacher")
    return report, z


def generate():
    key, x, aug, y = inputs("dinov3")
    ids = folds.folds(y)
    logits = []
    for seed in mv.SEEDS:
        logits.append(crossfit(x, aug, y, ids, seed))
        print("Teacher", seed, flush=True)
    z = torch.stack(logits)
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save(z, CACHE / "teacher.pt")
    save_result(
        "teacher.json",
        {
            "key": key,
            "logits": oof.digest(z),
            "fits": len(mv.SEEDS) * folds.K,
            "shape": list(z.shape),
        },
        directory=OUTPUT,
    )
    load(key, len(y))


if __name__ == "__main__":
    torch.set_num_threads(1)
    generate()
