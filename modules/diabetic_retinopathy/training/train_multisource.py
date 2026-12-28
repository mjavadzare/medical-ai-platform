"""Fit the two-source trial without importing or loading target features."""

import json

import torch
import torch.nn.functional as F

from modules.diabetic_retinopathy.evaluation import idrid
from modules.diabetic_retinopathy.evaluation.compare_mitigation import average
from modules.diabetic_retinopathy.evaluation.external_controls import (
    classification,
    cutoff,
    decisions,
)
from modules.diabetic_retinopathy.training.frame_features import load_view, partitions
from modules.diabetic_retinopathy.training.group_risk import GroupRisk
from modules.diabetic_retinopathy.training.mitigation import (
    CONFIG,
    SEEDS,
    predict,
    sample_weights,
)
from modules.diabetic_retinopathy.training.multisource_data import CACHE, OUTPUT, second
from modules.diabetic_retinopathy.training.train_domain_generalization import ENCODERS
from modules.diabetic_retinopathy.training.train_foundation import READOUTS, load_inputs
from modules.diabetic_retinopathy.training.train_grl import save_result

ARMS = ("pool", "equal", "dro", "mix")
SETTINGS = {
    **{k: CONFIG[k] for k in ("epochs", "batch", "lr", "weight_decay")},
    "eta": 0.05,
    "mix_max": 0.5,
}


def partners(groups, generator):
    """Draw one opposite-source donor of the same grade per training row."""
    ix = torch.empty_like(groups)
    for k in range(10):
        target = torch.where(groups == k)[0]
        donors = torch.where(groups == (k ^ 1))[0]
        if not len(donors):
            raise ValueError("Missing source-grade cell")
        ix[target] = donors[
            torch.randint(len(donors), (len(target),), generator=generator)
        ]
    return ix


def fit(x, y, domain, arm, seed, epochs=SETTINGS["epochs"]):
    if (
        arm not in ARMS
        or domain.shape != y.shape
        or not ((domain == 0) | (domain == 1)).all()
        or len(x) != len(y)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid training inputs")
    groups = 2 * y + domain
    risk = GroupRisk(groups, SETTINGS["eta"] if arm == "dro" else 0.0)
    pooled = sample_weights(y, None, False)
    torch.manual_seed(seed)
    head = torch.nn.Linear(x.size(1), 5)
    opt = torch.optim.AdamW(
        head.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    mixing = torch.Generator().manual_seed(seed + 1000)
    for _ in range(epochs):
        weights = pooled if arm == "pool" else risk.weights()
        if arm == "mix":
            donors = partners(groups, mixing)
            strength = torch.rand(len(x), 1, generator=mixing) * SETTINGS["mix_max"]
        for i in torch.randperm(len(y), generator=order).split(SETTINGS["batch"]):
            z = x[i]
            if arm == "mix":
                z = torch.lerp(z, x[donors[i]], strength[i])
            loss = (
                F.cross_entropy(head(z), y[i], reduction="none") * weights[i]
            ).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        if arm == "dro":
            with torch.no_grad():
                risk.update(F.cross_entropy(head(x), y, reduction="none"))
    return head.eval()


def inputs(frames, digest, encoder, extra):
    key, _, views = load_inputs(encoder, frames, digest)
    name, part = READOUTS[encoder]
    extra_x = idrid.load(name, extra["audit"])[extra["mask"]]
    if part is not None:
        extra_x = extra_x.chunk(2, 1)[part]
    train = torch.cat([views["train"]["original"], extra_x])
    return key, train, views["val"]["original"]


def restore(name, seed, key, dim):
    saved = torch.load(
        CACHE / f"{name}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if (
        saved["key"] != key
        or saved["seed"] != seed
        or saved["method"] != name
        or saved["settings"] != SETTINGS
    ):
        raise ValueError("Wrong multi-source checkpoint")
    head = torch.nn.Linear(dim, 5)
    head.load_state_dict(saved["head"])
    return head.eval()


def train():
    torch.set_num_threads(1)
    frames, digest = partitions()
    extra = second()
    a = torch.tensor(frames["train"].diagnosis.to_numpy()).long()
    b = extra["y"]
    y = torch.cat([a, b])
    domain = torch.cat([torch.zeros_like(a), torch.ones_like(b)])
    val = frames["val"].diagnosis.to_numpy()
    width = load_view(frames["val"], "val", "original", digest)["width"]
    methods = {}
    for encoder in ENCODERS:
        key, x, validation = inputs(frames, digest, encoder, extra)
        key = {
            "aptos": key,
            "idrid": extra["audit"]["all_rgb_sha256"],
            "encoder": encoder,
        }
        for arm in ARMS:
            name = f"{encoder}_multi_{arm}"
            runs = []
            for seed in SEEDS:
                head = fit(x, y, domain, arm, seed)
                torch.save(
                    {
                        "key": key,
                        "seed": seed,
                        "method": name,
                        "settings": SETTINGS,
                        "head": head.state_dict(),
                    },
                    CACHE / f"{name}_{seed}.pt",
                )
                p = predict(restore(name, seed, key, x.size(1)), validation)
                metrics = classification(val, p, width)
                cuts = {str(k): cutoff(val, p, k) for k in (2, 3)}
                runs.append(
                    {
                        "seed": seed,
                        "cutoffs": cuts,
                        "metrics": metrics,
                        "operating": decisions(val, p, cuts),
                    }
                )
            methods[name] = {
                "key": key,
                "runs": runs,
                "mean": average([r["metrics"] for r in runs]),
            }
            print(name, methods[name]["mean"]["macro_f1"], flush=True)
    save_result(
        "source.json",
        {
            "split_sha256": digest,
            "counts": {
                "aptos": torch.bincount(a).tolist(),
                "idrid": torch.bincount(b).tolist(),
            },
            "n_val": len(val),
            "settings": SETTINGS,
            "seeds": SEEDS,
            "methods": methods,
        },
        directory=OUTPUT,
    )


def read_source(digest):
    result = json.loads((OUTPUT / "source.json").read_text(encoding="utf-8"))
    if (
        result["split_sha256"] != digest
        or result["settings"] != SETTINGS
        or result["seeds"] != list(SEEDS)
        or set(result["methods"]) != {f"{e}_multi_{a}" for e in ENCODERS for a in ARMS}
    ):
        raise ValueError("Incorrect multi-source controls")
    return result


if __name__ == "__main__":
    train()
