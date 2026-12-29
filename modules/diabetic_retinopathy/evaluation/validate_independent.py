"""One locked external evaluation, with development replay and patient intervals."""

import csv

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, f1_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_defer as trial
from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import deepdrid, ood, patient_bootstrap
from modules.diabetic_retinopathy.training import defer, distill, oof
from modules.diabetic_retinopathy.training.train_grl import save_result


def replay():
    report, rows = trial.compute()
    prior = trial.folds.OUTPUT
    with (prior / "runs.csv").open(encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    if report != study.read(prior / "comparison.json") or expected != [
        {k: str(v) if v is not None else "" for k, v in row.items()} for row in rows
    ]:
        raise ValueError("Historical deferral results changed")
    return len(rows)


def metrics(y, pid, pred, teacher, keep):
    final = np.where(keep, pred, teacher)
    result = trial.metrics(y, pred, teacher, keep)
    missed = (y >= 3) & (final < 3)
    result.update(
        affected_patients=len(np.unique(pid[missed])),
        system_error=float((y != final).mean()),
        macro_f1=float(
            f1_score(y, final, labels=np.arange(5), average="macro", zero_division=0)
        ),
        qwk=float(
            cohen_kappa_score(y, final, labels=np.arange(5), weights="quadratic")
        ),
    )
    return result


def policies(name, seed, p, s, models):
    yield name, s["cal"], s["external"]
    if name == "soft":
        cal = defer.scores(p["cal"], models[str(seed)]["models"])
        target = defer.scores(p["external"], models[str(seed)]["models"])
        for key in cal:
            yield key, cal[key], target[key]


def cohort(site, mask, data, teacher, runs, models):
    y = data["grades"].numpy()[mask]
    patients = data["patients"].numpy()[mask]
    expert = teacher[mask]
    rows = []
    scores = {k: [] for k in ("gain_5", "soft", "direct_cost")}
    excess = []

    def record(policy, name, seed, pred, keep):
        rows.append(
            dict(
                policy=policy,
                method=name,
                site=site,
                seed=seed,
                **metrics(y, patients, pred, expert, keep),
            )
        )

    record("standalone", "teacher_only", None, expert, np.zeros(len(y), bool))
    for seed, name, p, s in runs:
        pred = p["external"][mask].argmax(1)
        if name == "soft":
            record("standalone", "soft_only", seed, pred, np.ones(len(y), bool))
            excess.append(
                defer.cost(*defer.outcomes(y, pred))
                - defer.cost(*defer.outcomes(y, expert))
            )
        for method, cal, external in policies(name, seed, p, s, models):
            score = external[mask]
            if method in scores:
                scores[method].append(score)
            cut = trial.selective.thresholds(cal)["80"]
            record("matched", method, seed, pred, trial.matched.accept(score))
            record("threshold", method, seed, pred, score < cut)
    pair = patient_bootstrap.compare(
        patients, {k: np.stack(v) for k, v in scores.items()}, np.stack(excess)
    )
    return rows, pair


@torch.no_grad()
def evaluate():
    historical = replay()
    print("Replayed", historical, "rows", flush=True)
    audit, data = deepdrid.load()
    source = oof.inputs()[0]
    held = oof.restore(source)
    split, heads, _, _, small, _ = study.source()
    if split != source["split"]:
        raise ValueError("Stale split")
    models = study.read(trial.folds.OUTPUT / "routers.json")["runs"]
    logits = torch.stack([head(data["dinov3"]) for head in heads])
    teacher = ood.prediction(logits.double().numpy())[0].argmax(1)
    features = {"cal": small["cal"], "external": data["convnextv2"]}
    runs = [
        (seed, *run)
        for seed in distill.SEEDS
        for run in trial.previous.students(
            seed, source, held, features, features.keys()
        )
    ]
    masks = {
        "primary": np.ones(len(teacher), bool),
        "sensitivity": data["strict"].numpy(),
    }
    rows, intervals = [], {}
    for site, mask in masks.items():
        if mask.sum() < 8:
            continue
        block, intervals[site] = cohort(site, mask, data, teacher, runs, models)
        rows.extend(block)
    means = trial.summarize(rows)
    for site, changes in intervals.items():
        methods = means["matched"][site]
        for a, b in patient_bootstrap.PAIRS:
            np.testing.assert_allclose(
                changes[a + "_minus_" + b]["delta"],
                methods[a]["cost_5"] - methods[b]["cost_5"],
                atol=1e-12,
            )
    report = {
        "audit": audit,
        "historical_rows": historical,
        "split": split,
        "means": means,
        "paired": intervals,
    }
    save_result("comparison.json", report, directory=deepdrid.OUTPUT)
    with (deepdrid.OUTPUT / "runs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("External rows", len(rows), intervals["primary"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
