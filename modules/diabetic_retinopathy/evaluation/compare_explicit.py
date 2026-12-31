"""Compare explicit supervision and artifact adjustment to weak supervision."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_lesion as previous
from modules.diabetic_retinopathy.training import explicit_model as model
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_explicit as study
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = study.data.OUTPUT
PRIMARY = "adjusted"
CONTRASTS = {
    "explicit_vs_weak": ("lesions", "complementary"),
    "fusion_gain": ("fusion", "dino_probe"),
    "adjustment": ("adjusted", "fusion"),
    "primary_vs_weak": ("adjusted", "complementary"),
}


def transfer(trained, associations):
    def predict(seed, bank, raw):
        net, features, y = trained[seed]
        x = bank["x"][:, :, 0, 1]
        target = model.blocks(x, raw["dinov3"].reshape(len(x), 2, -1), net)
        inputs = [np.concatenate(pair) for pair in zip(features, target, strict=True)]
        scores = {}
        for arm in model.ARMS:
            scores[arm] = model.classify(
                inputs, y, np.arange(len(y)), len(y) + np.arange(len(x)), arm
            )
            associations[arm].append(model.association(scores[arm], target[2]))
        return scores

    return predict


@torch.no_grad()
def evaluate():
    selection, trained = study.load()
    training, models = previous.study.load()
    training["arms"].update(selection["arms"])
    policy = previous.study.archived()
    with (previous.prev.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        history = {
            (r["site"], int(r["seed"]), r["method"]): r for r in csv.DictReader(f)
        }
    old = oof.study.read(previous.OUTPUT / "comparison.json")["sites"]
    records = []
    sites = {}
    for raw, batch in previous.frozen.frozen_batches(("joint",)):
        site = batch[0]
        associations = defaultdict(list)
        r = previous.assess(
            raw,
            batch,
            policy,
            models,
            training,
            history,
            records,
            additional=transfer(trained, associations),
            primary=PRIMARY,
            contrasts=CONTRASTS,
        )
        for k, v in old[site]["methods"].items():
            if v != r["methods"][k]:
                raise ValueError("Historical replay mismatch: " + site + " " + k)
        r["max_abs_proxy_correlation"] = {
            k: float(np.mean(v)) for k, v in associations.items()
        }
        sites[site] = r
        print(site, "verified", flush=True)
    save_result(
        "comparison.json",
        {
            "primary": PRIMARY,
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
