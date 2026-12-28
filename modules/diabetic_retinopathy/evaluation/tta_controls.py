"""Restore source statistics and verify historical scores before adaptation."""

import json

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import idrid, multisource_targets
from modules.diabetic_retinopathy.evaluation.compare_domain_generalization import (
    verify_run,
)
from modules.diabetic_retinopathy.evaluation.compare_multisource import score
from modules.diabetic_retinopathy.evaluation.external_validation import grade_matrix
from modules.diabetic_retinopathy.evaluation.online_adaptation import stream
from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.domain_generalization import project
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict
from modules.diabetic_retinopathy.training.multisource_data import second
from modules.diabetic_retinopathy.training.train_foundation import READOUTS

OUTPUT = multi.OUTPUT.parent / "test_time_adaptation"
PRIMARY = "dinov3_cls_multi_dro"
SINGLE = {
    "resnet50_identity_dro_plain_05": "dro_plain_05",
    "dinov3_cls_views_dro_plain_05": "dinov3_cls_views_dro_plain_05",
}
MODELS = (
    *SINGLE.values(),
    *(f"{e}_multi_{a}" for e in dg.ENCODERS for a in ("pool", "dro")),
)


def historical():
    return json.loads((multi.OUTPUT / "comparison.json").read_text(encoding="utf-8"))


def moments(train):
    sd, mu = torch.std_mean(train, dim=0, correction=0)
    return mu, sd


def sources(frames, digest):
    previous = dg.read_source(digest)
    both = multi.read_source(digest)
    extra = second()
    y = torch.tensor(frames["train"].diagnosis.to_numpy()).long()
    if torch.bincount(extra["y"]).tolist() != both["counts"]["idrid"]:
        raise ValueError("Changed IDRiD training cohort")
    for name, config, _, train, val, basis in dg.source_inputs(frames, digest, y):
        enc = config["encoder"]
        if name in SINGLE:
            record = previous["methods"][name]
            if config != record["spec"] or record["rank"] != basis.size(1):
                raise ValueError("Inconsistent source projection")
            yield name, record, config, train, val["original"], basis
        if config["projection"] == "identity" and config["recipe"] == "baseline":
            raw, part = READOUTS[enc]
            x = idrid.load(raw, extra["audit"])[extra["mask"]]
            if part is not None:
                x = x.chunk(2, 1)[part]
            combined = torch.cat((train, x))
            key = {
                "aptos": config["key"],
                "idrid": extra["audit"]["all_rgb_sha256"],
                "encoder": enc,
            }
            for recipe in ("pool", "dro"):
                trial = f"{enc}_multi_{recipe}"
                record = both["methods"][trial]
                if record["key"] != key:
                    raise ValueError("Inconsistent multi-source features")
                yield trial, record, key, combined, val["original"], basis


def verify_static(prior, y, width, mask, p, cuts, seed):
    values = score(y, width, mask, p, cuts)
    if (
        prior["seed"] != seed
        or prior["confusion"] != grade_matrix(y, p)
        or any(
            not np.isclose(v, prior[k], atol=1e-10, rtol=0) for k, v in values.items()
        )
    ):
        raise ValueError("Static predictions differ from multi-source report")


def restore_heads(name, record, config, train, val, basis, val_y):
    heads = []
    for seed, run in zip(SEEDS, record["runs"], strict=True):
        if name in SINGLE:
            head = dg.restore(dg.CACHE / f"{name}_{seed}.pt", config, seed, basis)
        else:
            head = multi.restore(name, seed, config, train.size(1))
        head.requires_grad_(False)
        cuts = verify_run(run, seed, val_y, predict(head, val))
        heads.append((head, cuts))
    return heads


def verified():
    """Complete the full replay gate before returning any models."""
    torch.set_num_threads(1)
    frames, digest = partitions()
    prior = historical()
    if prior["split_sha256"] != digest or prior["seeds"] != list(SEEDS):
        raise ValueError("Changed APTOS split or seeds")
    data = {t: multisource_targets.load(t) for t in multisource_targets.TARGETS}
    for t, (info, *_) in data.items():
        if info != prior["targets"][t]["audit"]:
            raise ValueError("Target audit changed")
    val_y = frames["val"].diagnosis.to_numpy()
    restored = {}
    for name, record, config, train, val, basis in sources(frames, digest):
        alias = SINGLE.get(name, name)
        stats = moments(train)
        inputs = {
            t: project(row[1][config["encoder"]], basis) for t, row in data.items()
        }
        heads = restore_heads(name, record, config, train, val, basis, val_y)
        for i, (head, cuts) in enumerate(heads):
            seed = SEEDS[i]
            for t, (_, _, y, width, mask) in data.items():
                stored = prior["targets"][t]["methods"][alias]["runs"][i]
                verify_static(
                    stored,
                    y,
                    width,
                    mask,
                    stream(head, inputs[t], stats, "static", None),
                    cuts,
                    seed,
                )
        restored[alias] = (stats, inputs, heads)
    if set(restored) != set(MODELS):
        raise ValueError("Incomplete replay")
    return prior, data, restored


if __name__ == "__main__":
    _, targets, models = verified()
    print(len(models) * len(SEEDS), "heads verified on", list(targets))
