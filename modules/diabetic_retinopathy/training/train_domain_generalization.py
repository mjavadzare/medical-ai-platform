"""Train source-only grading heads and freeze APTOS validation thresholds."""

import json

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation.compare_groupdro import GroupEvaluation
from modules.diabetic_retinopathy.evaluation.compare_mitigation import average, score
from modules.diabetic_retinopathy.evaluation.external_controls import (
    classification,
    cutoff,
    decisions,
    reference,
)
from modules.diabetic_retinopathy.training import mitigation, train_groupdro
from modules.diabetic_retinopathy.training.domain_generalization import (
    RANDOM_SEED,
    TRANSFORMS,
    fit_bases,
    project,
)
from modules.diabetic_retinopathy.training.frame_features import (
    ROOT,
    WORK,
    load_view,
    partitions,
)
from modules.diabetic_retinopathy.training.group_risk import BOUNDARY, group_ids
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict
from modules.diabetic_retinopathy.training.train_foundation import load_inputs
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = ROOT / "reports/domain_generalization"
CACHE = WORK / "domain_generalization"
ENCODERS = ("resnet50", "dinov3_cls")
RECIPES = ("baseline", "dro_plain_05")
CONTROLS = {
    "resnet50_identity_baseline": "baseline",
    "resnet50_identity_dro_plain_05": "dro_plain_05",
    "dinov3_cls_identity_baseline": "dinov3_cls_baseline",
}


def design():
    for encoder in ENCODERS:
        for transform in TRANSFORMS:
            for recipe in RECIPES:
                yield f"{encoder}_{transform}_{recipe}", encoder, transform, recipe


def spec(key, encoder, transform, recipe):
    return {
        "key": key,
        "encoder": encoder,
        "projection": transform,
        "boundary": BOUNDARY,
        "random_seed": RANDOM_SEED,
        "recipe": recipe,
        "training": mitigation.CONFIG
        if recipe == "baseline"
        else train_groupdro.spec(recipe),
    }


def fit(x, y, width, recipe, seed, **kwargs):
    if recipe not in RECIPES:
        raise ValueError("Unexpected training recipe")
    trainer = mitigation if recipe == "baseline" else train_groupdro
    head, _ = trainer.fit({"original": x}, y, width, recipe, seed, **kwargs)
    return head


def restore(path, config, seed, basis):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        state["spec"] != config
        or state["seed"] != seed
        or not torch.equal(basis, state["basis"])
    ):
        raise ValueError("Mismatched source projection or head")
    head = torch.nn.Linear(basis.size(0), 5)
    head.load_state_dict(state["head"])
    return head.eval()


def source_inputs(frames, digest, y):
    for encoder in ENCODERS:
        key, width, views = load_inputs(encoder, frames, digest)
        bases = fit_bases(views["train"], y, width)
        for transform, basis in bases.items():
            train = project(views["train"]["original"], basis)
            val = {
                k: project(views["val"][k], basis)
                for k in ("original", "gray_96", "scale")
            }
            for recipe in RECIPES:
                name = f"{encoder}_{transform}_{recipe}"
                yield (
                    name,
                    spec(key, encoder, transform, recipe),
                    width,
                    train,
                    val,
                    basis,
                )


def validate(head, val, y, data, groups):
    p = predict(head, val["original"])
    cutoffs = {str(k): cutoff(y, p, k) for k in (2, 3)}
    metrics = classification(y, p, data["width"])
    metrics["worst_recall"] = groups.score(y, p)[0]["worst_recall"]
    for view in ("gray_96", "scale"):
        delta = np.abs(score(predict(head, val[view])) - score(p))
        metrics[view] = float(
            delta[data["eligible"].numpy()].mean()
            if view == "gray_96"
            else delta.mean()
        )
    metrics["primary"] = (metrics["gray_96"] + metrics["scale"]) / 2
    return {
        "cutoffs": cutoffs,
        "metrics": metrics,
        "operating": decisions(y, p, cutoffs),
    }


def train_all():
    torch.set_num_threads(1)
    frames, digest = partitions()
    prior = reference(digest)
    y = torch.tensor(frames["train"].diagnosis.to_numpy(), dtype=torch.long)
    val_y = frames["val"].diagnosis.to_numpy()
    data = load_view(frames["val"], "val", "original", digest)
    groups = GroupEvaluation(
        group_ids(torch.tensor(val_y).long(), data["width"]).numpy(), draws=1
    )
    if groups.counts != prior["counts"]:
        raise ValueError("Validation groups changed")
    CACHE.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, config, width, x, val, basis in source_inputs(frames, digest, y):
        runs = []
        for seed in SEEDS:
            head = fit(x, y, width, config["recipe"], seed)
            path = CACHE / f"{name}_{seed}.pt"
            torch.save(
                {
                    "spec": config,
                    "basis": basis,
                    "seed": seed,
                    "head": head.state_dict(),
                },
                path,
            )
            loaded = restore(path, config, seed, basis)
            np.testing.assert_array_equal(
                predict(head, val["original"]), predict(loaded, val["original"])
            )
            runs.append({"seed": seed, **validate(loaded, val, val_y, data, groups)})
        means = average([r["metrics"] for r in runs])
        if name in CONTROLS:
            previous = prior["methods"][CONTROLS[name]]["mean"]
            for k, v in means.items():
                np.testing.assert_allclose(
                    v, previous[k], atol=1e-12, rtol=0, err_msg=f"{name}/{k}"
                )
        results[name] = {
            "spec": config,
            "rank": basis.size(1),
            "runs": runs,
            "mean": means,
        }
        print(name, round(means["macro_f1"], 4), round(means["primary"], 4), flush=True)
    save_result(
        "source.json",
        {
            "partition": "aptos/val/primary",
            "split_sha256": digest,
            "torch": str(torch.__version__),
            "n_train": len(y),
            "n_val": len(val_y),
            "counts": groups.counts,
            "seeds": SEEDS,
            "methods": results,
        },
        directory=OUTPUT,
    )


def read_source(digest):
    report = json.loads((OUTPUT / "source.json").read_text(encoding="utf-8"))
    if (
        report["partition"] != "aptos/val/primary"
        or report["split_sha256"] != digest
        or report["seeds"] != list(SEEDS)
        or set(report["methods"]) != {d[0] for d in design()}
    ):
        raise ValueError("Wrong source report")
    return report


if __name__ == "__main__":
    train_all()
