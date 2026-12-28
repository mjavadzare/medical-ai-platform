"""Score the locked source-only study on the previously audited IDRiD inputs."""

import json

import numpy as np
import torch
from sklearn.metrics import f1_score

from modules.diabetic_retinopathy.evaluation import (
    external_validation as external,
)
from modules.diabetic_retinopathy.evaluation import (
    idrid,
)
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    average,
    paired_intervals,
)
from modules.diabetic_retinopathy.evaluation.external_controls import (
    SELECTED,
    classification,
    decisions,
    reference,
)
from modules.diabetic_retinopathy.evaluation.frame_probe import silhouette
from modules.diabetic_retinopathy.evaluation.idrid_pairs import screen
from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training.domain_generalization import project
from modules.diabetic_retinopathy.training.frame_features import partitions
from modules.diabetic_retinopathy.training.mitigation import SEEDS, predict
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = "resnet50_joint_dro_plain_05"
REFERENCES = ("consistent", SELECTED)
CONTRASTS = [
    (name, name.replace("_joint_", "_identity_"))
    for name, _, transform, _ in dg.design()
    if transform == "joint"
] + [(PRIMARY, name) for name in REFERENCES]


def previous(study):
    data = json.loads((idrid.OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    if (
        data["aptos_split_sha256"] != study["split_sha256"]
        or data["seeds"] != list(SEEDS)
        or data["selection"] != SELECTED
        or set(data["methods"]) != set(study["methods"])
    ):
        raise ValueError("Changed historical comparison")
    return data


def cohort(prior):
    info, images, y, parts, keep = idrid.cohort()
    if info != prior["cohort"]:
        raise ValueError("IDRiD audit changed")
    keep_geo, review = screen(images[keep])
    if review != prior["geometric_review"]:
        raise ValueError("Geometric review changed")
    geometric = keep.copy()
    geometric[keep] = keep_geo
    subsets = {
        "all": np.ones(len(y), bool),
        "source_train": parts == "train",
        "source_test": parts == "test",
        "geometric_sensitivity": geometric,
    }
    width = torch.tensor([silhouette(im, 25)[0][2] for im in images[keep]])
    inputs = external.load_inputs(info)
    return inputs, y, width, keep, subsets, external.stratified(y[keep], parts[keep])


def models(frames, digest, source, inputs, locks):
    train_y = torch.tensor(frames["train"].diagnosis.to_numpy(), dtype=torch.long)
    val_y = frames["val"].diagnosis.to_numpy()
    for name, config, _, _, val, basis in dg.source_inputs(frames, digest, train_y):
        entry = source["methods"][name]
        if entry["spec"] != config or entry["rank"] != basis.size(1):
            raise ValueError("Unexpected source configuration")
        x = project(inputs[config["encoder"]], basis)
        for seed, run in zip(SEEDS, entry["runs"], strict=True):
            head = dg.restore(dg.CACHE / f"{name}_{seed}.pt", config, seed, basis)
            p = predict(head, val["original"])
            cutoffs = verify_run(run, seed, val_y, p)
            yield name, seed, cutoffs, predict(head, x)
    for name, seed, encoder, head, stats, p in external.frozen_heads(frames, digest):
        if name in REFERENCES:
            if stats is not None:
                raise ValueError("Unexpected comparator scaling")
            cutoffs = external.verify_cutoffs(locks[name], encoder, seed, val_y, p)
            yield name, seed, cutoffs, predict(head, inputs[encoder])


def verify_run(run, seed, y, p):
    if (
        run["seed"] != seed
        or run["cutoffs"] != {str(k): external.cutoff(y, p, k) for k in (2, 3)}
        or run["operating"] != decisions(y, p, run["cutoffs"])
    ):
        raise ValueError("Changed source operating point")
    return run["cutoffs"]


def evaluate_run(y, p, keep, width, subsets, cutoffs):
    yy, pp = y[keep], p[keep]
    metrics = {**classification(yy, pp, width), **decisions(yy, pp, cutoffs)}
    sensitivity = {
        label: float(
            f1_score(
                y[mask],
                p[mask].argmax(1),
                labels=range(5),
                average="macro",
                zero_division=0,
            )
        )
        for label, mask in subsets.items()
    }
    return metrics, sensitivity, external.grade_matrix(yy, pp)


def check_replay(row, historical):
    if row["runs"] != historical["runs"]:
        raise ValueError("Changed IDRiD control scores")
    for subset, f1 in row["sensitivity_f1"].items():
        if f1 != historical["means"][subset]["macro_f1"]:
            raise ValueError("Changed IDRiD sensitivity analysis")


def contrasts(draws, results):
    return [
        {
            "candidate": name,
            "reference": ref,
            "delta": {
                k: float(v - results[ref]["mean"][k])
                for k, v in results[name]["mean"].items()
            },
            "interval_95": paired_intervals(draws[name], draws[ref]),
        }
        for name, ref in CONTRASTS
    ]


def evaluate():
    torch.set_num_threads(1)
    frames, digest = partitions()
    study = reference(digest)
    locks = external.load_locks(study)
    prior = previous(study)
    source = dg.read_source(digest)
    inputs, y, width, keep, subsets, idx = cohort(prior)
    focus = {arm for pair in CONTRASTS for arm in pair}
    results, draws = {}, {}
    for name, seed, cutoffs, p in models(frames, digest, source, inputs, locks):
        metrics, sensitivity, matrix = evaluate_run(y, p, keep, width, subsets, cutoffs)
        row = results.setdefault(name, {"runs": [], "metrics": [], "subsets": []})
        row["runs"].append({"seed": seed, **metrics, "confusion": matrix})
        row["metrics"].append(metrics)
        row["subsets"].append(sensitivity)
        if name in focus:
            draws.setdefault(name, []).append(
                external.bootstrap(y[keep], p[keep], cutoffs, idx)
            )
        if seed == SEEDS[-1]:
            row["mean"] = average(row.pop("metrics"))
            row["sensitivity_f1"] = average(row.pop("subsets"))
            if name in dg.CONTROLS or name in REFERENCES:
                check_replay(row, prior["methods"][dg.CONTROLS.get(name, name)])
            print(name, round(row["mean"]["macro_f1"], 4), flush=True)
    if set(results) != set(source["methods"]) | set(REFERENCES) or any(
        [r["seed"] for r in row["runs"]] != list(SEEDS) for row in results.values()
    ):
        raise ValueError("Incomplete IDRiD results")
    save_result(
        "comparison.json",
        {
            "aptos_split_sha256": digest,
            "cohort": prior["cohort"],
            "geometric_review": prior["geometric_review"],
            "seeds": SEEDS,
            "bootstrap_draws": DRAWS,
            "primary": PRIMARY,
            "contrasts": contrasts({k: average(v) for k, v in draws.items()}, results),
            "methods": results,
        },
        directory=dg.OUTPUT,
    )


if __name__ == "__main__":
    evaluate()
