"""Compare learned patient decisions with same-cohort image policy replays."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import multiview_metrics as metrics
from modules.diabetic_retinopathy.evaluation import ood
from modules.diabetic_retinopathy.evaluation import validate_independent as old
from modules.diabetic_retinopathy.training import defer, distill
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result


def pooled(p):
    return p.reshape(-1, 2, 2, 5).mean(2).argmax(2)


def historical(raw):
    split, heads, *_ = study.source()
    y = raw["grades"].numpy()
    pid = raw["patients"].numpy()
    teacher = ood.prediction(
        torch.stack([h(raw["dinov3"]) for h in heads]).double().numpy()
    )[0]
    models = study.read(old.trial.folds.OUTPUT / "routers.json")["runs"]
    with (data.deepdrid.OUTPUT / "runs.csv").open(encoding="utf-8") as f:
        prior = {
            (r["method"], r["seed"]): r
            for r in csv.DictReader(f)
            if r["site"] == "primary" and r["policy"] != "threshold"
        }

    def check(name, seed, p, keep):
        row = prior[name, str(seed or "")]
        replay = old.metrics(y, pid, p.argmax(1), teacher.argmax(1), keep)
        if any(float(row[k]) != v for k, v in replay.items()):
            raise ValueError("Changed historical predictions")
        final = np.where(keep[:, None], p, teacher)
        return (
            "prior_" + name,
            seed,
            pooled(final),
            None,
            int((~keep).sum()),
            len(np.unique(pid[~keep])),
        )

    yield check("teacher_only", None, teacher, np.zeros(len(y), bool))
    for seed in mv.SEEDS:
        model, mu, scale = distill.restore("soft", seed, split)
        z = model((raw["convnextv2"] - mu) / scale)[0]
        p, s = ood.prediction(z.double().numpy()[None])
        yield check("soft_only", seed, p, np.ones(len(y), bool))
        scores = defer.scores(p, models[str(seed)]["models"])
        scores["soft"] = s["confidence"]
        for name in ("soft", "gain_5", "direct_cost"):
            yield check(name, seed, p, old.trial.matched.accept(scores[name]))


def predict(raw, audit, record, name, arm, seed):
    model, mu, scale = mv.restore(name, arm, seed, audit)
    trained = record["runs"][f"{name}_{arm}_{seed}"]
    if (
        mv.oof.digest(torch.cat([p.flatten() for p in model.parameters()]))
        != trained["weights"]
    ):
        raise ValueError("Changed head")
    x = ((raw[name] - mu) / scale).reshape(-1, 2, 2, len(mu))
    z, q = model(x)
    return z.double().softmax(-1).numpy(), None if q is None else q.double().softmax(
        -1
    ).numpy()


def predictions(raw, audit, record):
    yield from historical(raw)
    for seed in mv.SEEDS:
        joint = []
        for name in data.ENCODERS:
            calls = len(raw[name]) // 4 if name == "dinov3" else 0
            for arm in mv.ARMS:
                p, q = predict(raw, audit, record, name, arm, seed)
                if arm == "view":
                    for i in range(2):
                        yield (
                            f"{name}_field{i + 1}",
                            seed,
                            p[:, :, i].argmax(2),
                            None,
                            2 * calls,
                            calls,
                        )
                    yield (
                        name + "_late",
                        seed,
                        p.mean(2).argmax(2),
                        None,
                        4 * calls,
                        calls,
                    )
                elif arm == "joint":
                    joint.extend((p, q))
                    yield name + "_joint_max", seed, p.argmax(2), None, 4 * calls, calls
                    yield (
                        name + "_joint",
                        seed,
                        p.argmax(2),
                        q.argmax(1),
                        4 * calls,
                        calls,
                    )
                else:
                    yield name + "_" + arm, seed, p.argmax(2), None, 4 * calls, calls
        for rule in ("confidence", "direct"):
            eye, patient, n = metrics.route(*joint, rule)
            yield "route_" + rule, seed, eye, patient, n * 4, n


def summarize(rows):
    methods = defaultdict(list)
    for row in rows:
        methods[row["method"]].append(row)
    means = {}
    for name, block in methods.items():
        expected = [None] if name == "prior_teacher_only" else list(mv.SEEDS)
        if [r["seed"] for r in block] != expected:
            raise ValueError("Unmatched seeds")
        means[name] = {
            k: None
            if all(r[k] is None for r in block)
            else float(np.mean([r[k] for r in block]))
            for k in block[0]
            if k not in ("method", "seed")
        }
    return means


def compare(losses, means):
    pairs = [
        ("route_direct", "route_confidence"),
        ("route_direct", "prior_direct_cost"),
    ]
    for encoder in data.ENCODERS:
        pairs.extend(
            (encoder + "_" + a, encoder + "_" + b)
            for a, b in (
                ("joint", "late"),
                ("joint", "joint_max"),
                ("late", "field1"),
                ("late", "field2"),
                ("attention", "mean"),
                ("joint", "attention"),
            )
        )
        pairs.append(
            (
                encoder + "_joint",
                "prior_soft_only" if encoder == "convnextv2" else "prior_teacher_only",
            )
        )
    changes = {}
    for a, b in pairs:
        x = np.stack(losses[a])
        y = np.stack(losses[b])
        if b == "prior_teacher_only":
            y = np.repeat(y, len(mv.SEEDS), axis=0)
        row = metrics.paired(x, y)
        for k, values in row.items():
            np.testing.assert_allclose(
                values["delta"], means[a][k] - means[b][k], atol=1e-12
            )
        changes[a + "_minus_" + b] = row
    return changes


@torch.no_grad()
def evaluate():
    ref, raw, grades = data.validation()
    record = study.read(data.OUTPUT / "training.json")
    audit = study.read(data.OUTPUT / "audit.json")
    if (
        record["audit"] != audit
        or record["config"] != mv.CONFIG
        or ref["sha256"] != audit["key"]["validation_sha256"]
    ):
        raise ValueError("Changed experiment inputs")
    rows, losses = [], defaultdict(list)
    for name, seed, eye, patient, views, patients in predictions(raw, audit, record):
        stats, loss = metrics.evaluate(grades.numpy(), eye, patient)
        rows.append(
            dict(
                method=name,
                seed=seed,
                dino_views=views,
                dino_patients=patients,
                **stats,
            )
        )
        losses[name].append(loss)
    means = summarize(rows)
    changes = compare(losses, means)
    save_result(
        "comparison.json",
        {"means": means, "paired": changes, "validation": audit["key"]["validation"]},
        directory=data.OUTPUT,
    )
    with (data.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows", changes["convnextv2_joint_minus_convnextv2_late"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
