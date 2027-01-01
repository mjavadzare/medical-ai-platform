"""Measure paired fusion stability and patient decisions on the historical screens."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_explicit as explicit
from modules.diabetic_retinopathy.evaluation import compare_lesion as previous
from modules.diabetic_retinopathy.training import explicit_model as model
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_counterfactual as study
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = study.data.OUTPUT
PRIMARY = "consistent"
CONTRASTS = {
    "augmentation": ("augment", "fusion"),
    "guard": ("guarded", "augment"),
    "consistency": (PRIMARY, "guarded"),
    "total": (PRIMARY, "fusion"),
}


def scores(learned, x, emb):
    net, source, y = learned
    target = model.blocks(x, emb, net)
    inputs = [np.concatenate(pair) for pair in zip(source, target, strict=True)]
    return model.classify(
        inputs, y, np.arange(len(y)), len(y) + np.arange(len(x)), "fusion"
    )


def drift_summary(changes):
    means = {arm: np.stack(rows).mean(0) for arm, rows in changes.items()}
    count = len(means["fusion"])
    ix = np.random.default_rng(42).integers(count, size=(2000, count))
    result = {}
    for arm, avg in means.items():
        delta = avg - means["fusion"]
        result[arm] = {
            "mae": float(avg.mean()),
            "sample": count,
            "delta": float(delta.mean()),
            "ci95": np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
        }
    return result


def transfer(old, trained, sample, changes):
    baseline = explicit.transfer(old, defaultdict(list))

    def predict(seed, bank, raw):
        result = baseline(seed, bank, raw)
        x = bank["x"][:, :, 0, 1]
        emb = raw["dinov3"].reshape(len(x), 2, -1)
        for arm in ("fusion", *study.ARMS):
            learned = old[seed] if arm == "fusion" else trained[arm, seed]
            if arm != "fusion":
                result[arm] = scores(learned, x, emb)
            if sample is not None:
                ix = sample["index"]
                changed = scores(learned, sample["changed"], emb[ix])
                changes[arm].append(np.abs(result[arm][ix.numpy()] - changed))
        return result

    return predict


@torch.no_grad()
def evaluate():
    current, trained = study.load()
    selection, old = study.old.load()
    cutoff = selection["arms"]["fusion"]["constrained"]["selected"]["threshold"]
    if cutoff != 0.35:
        raise ValueError("Changed fusion cutoff")
    training, models = previous.study.load()
    training["arms"].update(selection["arms"])
    training["arms"].update(current["arms"])
    policy = previous.study.archived()
    with (previous.prev.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        history = {
            (r["site"], int(r["seed"]), r["method"]): r for r in csv.DictReader(f)
        }
    archived = oof.study.read(explicit.OUTPUT / "comparison.json")["sites"]
    records = []
    sites = {}
    for raw, batch in previous.frozen.frozen_batches(("joint",)):
        site = batch[0]
        sample = None if site.endswith("_strict") else study.data.load(site)
        changes = defaultdict(list)
        r = previous.assess(
            raw,
            batch,
            policy,
            models,
            training,
            history,
            records,
            additional=transfer(old, trained, sample, changes),
            primary=PRIMARY,
            contrasts=CONTRASTS,
            pair_reference="fusion",
            shared_cutoffs=dict.fromkeys(study.ARMS, cutoff),
        )
        for k, v in archived[site]["methods"].items():
            if v != r["methods"][k]:
                raise ValueError("Changed historical outcomes")
        if changes:
            r["compound"] = drift_summary(changes)
        sites[site] = r
        print(site, "verified", flush=True)
    save_result(
        "comparison.json",
        {
            "primary": PRIMARY,
            "shared_cutoff": cutoff,
            "draws": previous.prev.DRAWS,
            "sites": sites,
            "cross_site": all(sites[k]["promising"] for k in previous.frozen.SOURCES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
