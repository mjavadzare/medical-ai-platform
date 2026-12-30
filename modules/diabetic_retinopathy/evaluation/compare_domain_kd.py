"""Compare compact patient graders and referrals on the two previous screens."""

import csv
import json
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_encoders as previous
from modules.diabetic_retinopathy.evaluation import compare_patient_external as external
from modules.diabetic_retinopathy.evaluation import compare_robust as prior
from modules.diabetic_retinopathy.evaluation import (
    patient_data,
    patient_frozen,
    robust_metrics,
    tianjin,
)
from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import encoder_specific as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = kd.teacher.OUTPUT
CONTROLS = ("original", "geometry", "interpolation", "consistent", "specific")
METHODS = ("atto", "dino", "direct", "patient")


def transfer(p, q, y):
    # Compare each student with its own full-data fallback on all patients.
    a, b = p.argmax(1), q.argmax(1)
    zero = (b == 0) & (y == 0)
    return {
        "agreement": float((a == b).mean()),
        "uncertainty_gap": float(np.abs(p.max(1) - q.max(1)).mean()),
        "brier": float(np.square(p - np.eye(5)[y]).sum(1).mean()),
        "teacher_zero_correct": int(zero.sum()),
        "both_zero_correct": int((zero & (a == 0)).sum()),
    }


def standalone(trials, y, draws=2000, *, candidate=kd.PRIMARY, reference="specific"):
    # No ranking is applied to a standalone student. Work on paired differences
    # before resampling, keeping both eyes and all model seeds together.
    scores = robust_metrics.inputs(trials[candidate], y)
    control = robust_metrics.inputs(trials[reference], y)
    delta = scores[1] - control[1]
    norm = scores[3]
    per_seed = delta.sum(1) / norm
    average = delta.mean(0)
    parts = []
    for ix in robust_metrics.resamples(y, draws, observed_only=True):
        parts.append(average[ix].sum(1) / norm)
    samples = np.concatenate(parts)
    return {
        k: {
            "delta": float(per_seed[:, i].mean()),
            "per_seed": per_seed[:, i].tolist(),
            "ci95": np.quantile(samples[:, i], [0.025, 0.975]).tolist(),
            "draws": draws,
        }
        for i, k in enumerate(robust_metrics.KEYS)
    }


def predict(inputs, models, original, arm, seed):
    if arm == "original":
        return [
            patient_frozen.prior.base.predict(
                inputs, original["audit"], original, name, "joint", seed
            )
            for name in data.ENCODERS
        ]
    return [
        prior.predict(inputs[name], *models[arm, seed, name]) for name in data.ENCODERS
    ]


def summarize_transfer(rows):
    result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    denom = result["teacher_zero_correct"]
    result["zero_retention"] = result["both_zero_correct"] / denom if denom else None
    return result


def analyze(
    site,
    entry,
    models,
    routers,
    original,
    expected,
    records,
    *,
    controls=CONTROLS,
    arms=kd.ARMS,
    candidate=kd.PRIMARY,
    reference="specific",
    diagnostics=transfer,
):
    mask = (
        entry["strict"]
        if site.endswith("_strict")
        else torch.ones_like(entry["strict"])
    )
    raw, grades = external.subset(entry, 1, mask)
    x = {k: patient_frozen.expand(v, 1) for k, v in raw.items()}
    y = grades.amax(1).numpy()
    budget = len(y) - len(y) * 4 // 5
    outcomes, trials = {}, {}
    for arm in (*controls, *arms):
        rows, stats = [], []
        samples, matrices = defaultdict(list), defaultdict(list)
        for seed in mv.SEEDS:
            a, b = predict(x, models, original, arm, seed)
            stats.append(diagnostics(a[1], b[1], y))
            block = patient_frozen.prior.evaluate_seed(
                grades.numpy(),
                a,
                b,
                routers[str(seed)]["models"],
                seed,
                samples,
                matrices=matrices,
            )
            for r in block:
                method = r["method"]
                if method not in METHODS:
                    continue
                matrix = matrices[method][-1]
                r["zero_recall"] = float(matrix[0, 0] / matrix[0].sum())
                row = {k: r[k] for k in previous.METRICS}
                if row["dino_patients"] != {"atto": 0, "dino": len(y)}.get(
                    method, budget
                ):
                    raise ValueError("Changed referral budget")
                if arm in controls and row != expected.pop((site, arm, method, seed)):
                    raise ValueError("Changed historical run")
                rows.append({"method": method, "seed": seed, **row})
                records.append({"site": site, "arm": arm, **rows[-1]})
        means = patient_frozen.prior.base.summarize(rows)
        if arm in arms and means["dino"] != outcomes[reference]["dino"]:
            raise ValueError("Changed referral teacher")
        frac = budget / len(y)
        outcomes[arm] = {
            **means,
            "transfer": summarize_transfer(stats),
            "uniform_cost": (1 - frac) * means["atto"]["patient_cost"]
            + frac * means["dino"]["patient_cost"],
        }
        if arm in (candidate, reference):
            trials[arm] = samples["patient"]
    comparisons = {
        "atto": standalone(trials, y, candidate=candidate, reference=reference),
        "patient": robust_metrics.paired(trials, y, candidate, observed_only=True)[
            reference
        ],
    }
    for method, metrics in comparisons.items():
        for k in ("patient_cost", "patient_error", "zero_recall"):
            diff = outcomes[candidate][method][k] - outcomes[reference][method][k]
            np.testing.assert_allclose(metrics[k]["delta"], diff, atol=1e-12)
    print(site, len(y), budget, flush=True)
    return {
        "sample": data.counts(grades),
        "budget": budget,
        "outcomes": outcomes,
        f"{candidate}_minus_{reference}": comparisons,
    }


@torch.no_grad()
def evaluate():
    models = {**prior.load_models(), **previous.combine(study.load()), **kd.load()}
    for arm in kd.ARMS:
        for seed in mv.SEEDS:
            models[arm, seed, "dinov3"] = models["specific", seed, "dinov3"]
    routers = json.loads(patient_frozen.checked("disagreement/routers.json"))["runs"]
    original = json.loads(patient_frozen.checked("multiview/training.json"))
    records, sites = [], {}
    for source in ("eyepacs", "tianjin"):
        with (study.OUTPUT / (source + ".csv")).open(encoding="utf8") as f:
            expected = {
                (r["site"], r["arm"], r["method"], int(r["seed"])): {
                    k: float(r[k]) for k in previous.METRICS
                }
                for r in csv.DictReader(f)
                if r["arm"] in CONTROLS and r["method"] in METHODS
            }
        entry = patient_data.load(source) if source == "eyepacs" else tianjin.load()
        for site in (source, source + "_strict"):
            sites[site] = analyze(
                site, entry, models, routers, original, expected, records
            )
        if expected:
            raise ValueError("Missing historical controls")
    save_result(
        "comparison.json", {"config": kd.CONFIG, "sites": sites}, directory=OUTPUT
    )
    with (OUTPUT / "runs.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
