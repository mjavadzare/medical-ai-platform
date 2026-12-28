"""Evaluate source-locked referral decisions and retrospective error rankings."""

import csv
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from modules.diabetic_retinopathy.evaluation import online_adaptation as online
from modules.diabetic_retinopathy.evaluation import tta_controls as controls
from modules.diabetic_retinopathy.evaluation.compare_mitigation import (
    DRAWS,
    stratified_indices,
)
from modules.diabetic_retinopathy.evaluation.fit_selective import (
    OUTPUT,
    calibrate,
    predictions,
)
from modules.diabetic_retinopathy.evaluation.selective import (
    LEVELS,
    RULES,
    decisions,
    features,
    risk_curve,
    uncertainty,
)
from modules.diabetic_retinopathy.training.train_grl import save_result


def probability_metrics(wrong, risk):
    bins = np.minimum((10 * risk).astype(int), 9)
    return {
        "brier": float(np.mean((wrong - risk) ** 2)),
        "ece": float(np.abs(np.bincount(bins, weights=wrong - risk)).sum() / len(risk)),
    }


def ranking(wrong, score, probability):
    curve = risk_curve(wrong, score)
    result = {
        "aurc": float(curve.mean()),
        "error_auroc": float(roc_auc_score(wrong, score))
        if len(np.unique(wrong)) > 1
        else None,
        **{f"risk_{k}": float(curve[len(curve) * k // 100 - 1]) for k in LEVELS},
    }
    if probability:
        result.update(probability_metrics(wrong, score))
    return result, curve


def paired(y, wrong, scores, draws=DRAWS):
    def delta(ix):
        return float(
            risk_curve(wrong[ix], scores["learned"][ix]).mean()
            - risk_curve(wrong[ix], scores["confidence"][ix]).mean()
        )

    changes = [delta(ix) for ix in stratified_indices(y, draws)]
    return {
        "delta": delta(np.arange(len(y))),
        "interval_95": np.quantile(changes, [0.025, 0.975]).tolist(),
    }


def macro(y, p):
    return float(
        f1_score(y, p.argmax(1), labels=range(5), average="macro", zero_division=0)
    )


def summarize(y, batches, lock, primary=False):
    individual = []
    predictions_by_order = []
    f1 = []
    scores = {k: [] for k in RULES}
    for members in batches:
        for p in members:
            errors = p.argmax(1) != y
            individual.append(
                [macro(y, p), errors.mean(), risk_curve(errors, 1 - p.max(1)).mean()]
            )
        p, x = features(members)
        f1.append(macro(y, p))
        predictions_by_order.append(p.argmax(1))
        for name, s in uncertainty(x, lock["model"]).items():
            scores[name].append(s)
    pred = np.stack(predictions_by_order)
    wrong = pred != y
    if primary and len(pred) != 1:
        raise ValueError("Primary comparison requires one static ensemble")
    single_f1, single_error, single_aurc = np.mean(individual, axis=0)
    result = {
        "individual_f1": single_f1,
        "individual_error": single_error,
        "individual_aurc": single_aurc,
        "orders": len(pred),
        "ensemble_f1": float(np.mean(f1)),
        "full_error": float(wrong.mean()),
        "full_mae": float(np.abs(pred - y).mean()),
        "misses": int(((pred < 3) & (y >= 3)).sum()),
        "rules": {},
    }
    for name, rows in scores.items():
        metrics, curves = zip(
            *(
                ranking(bad, s, name in ("confidence", "learned"))
                for bad, s in zip(wrong, rows, strict=True)
            ),
            strict=True,
        )
        summary = {
            k: float(np.mean([m[k] for m in metrics]))
            if all(m[k] is not None for m in metrics)
            else None
            for k in metrics[0]
        }
        summary["transferred"] = {
            k: decisions(np.tile(y, len(pred)), pred.ravel(), np.concatenate(rows), cut)
            for k, cut in lock["limits"][name].items()
        }
        if primary:
            summary["curve"] = curves[0].tolist()
        result["rules"][name] = summary
    if primary:
        result["learned_minus_confidence"] = paired(
            y, wrong[0], {k: v[0] for k, v in scores.items()}
        )
    return result


def evaluate_target(data, models, locks, prior):
    info, _, y, _, mask = data
    t = info["target"]
    if prior["audit"] != info:
        raise ValueError("Changed target audit")
    methods = {}
    for name, (stats, inputs, heads) in models.items():
        x = inputs[t]
        methods[name] = {}
        for method in online.METHODS:
            primary = name == controls.PRIMARY and method == "static"
            lock = locks["methods"][name][method]
            row = summarize(y, predictions(heads, x, stats, method), lock, primary)
            earlier = prior["methods"][name][method]["mean"]["macro_f1"]
            if not np.isclose(row["individual_f1"], earlier, rtol=0, atol=1e-10):
                raise ValueError(f"Changed benchmark {name}/{method}")
            if primary:
                screened = summarize(
                    y[mask], predictions(heads, x[mask], stats, method), lock
                )
                row["screened_aurc"] = {
                    k: v["aurc"] for k, v in screened["rules"].items()
                }
                print(t, row["learned_minus_confidence"], flush=True)
            methods[name][method] = row
    return {"audit": info, "methods": methods}


def records(targets):
    for target, entry in targets.items():
        for model, methods in entry["methods"].items():
            for method, arm in methods.items():
                for rule, metrics in arm["rules"].items():
                    for level, policy in metrics["transferred"].items():
                        yield {
                            "target": target,
                            "model": model,
                            "adaptation": method,
                            "rule": rule,
                            "nominal_percent": level,
                            "orders": arm["orders"],
                            "individual_f1": arm["individual_f1"],
                            "ensemble_f1": arm["ensemble_f1"],
                            "individual_error": arm["individual_error"],
                            "full_error": arm["full_error"],
                            "individual_aurc": arm["individual_aurc"],
                            "aurc": metrics["aurc"],
                            "error_auroc": metrics["error_auroc"],
                            "brier": metrics.get("brier"),
                            "ece": metrics.get("ece"),
                            "matched_risk": metrics[f"risk_{level}"],
                            **{
                                k: v
                                for k, v in policy.items()
                                if k != "referred_by_grade" and not k.startswith("kept")
                            },
                            **{
                                k + "_per_order": policy[k] / arm["orders"]
                                for k in ("kept", "kept_errors", "kept_misses")
                            },
                            **{
                                f"referred_grade_{k}_per_order": v / arm["orders"]
                                for k, v in enumerate(policy["referred_by_grade"])
                            },
                        }


def evaluate():
    locks = json.loads((OUTPUT / "locks.json").read_text(encoding="utf-8"))
    if locks != calibrate():
        raise ValueError("Changed APTOS error models or thresholds")
    prior = json.loads(
        (controls.OUTPUT / "comparison.json").read_text(encoding="utf-8")
    )
    if (
        prior["split_sha256"] != locks["split_sha256"]
        or prior["orders"] != locks["orders"]
        or prior["seeds"] != locks["seeds"]
    ):
        raise ValueError("Unexpected TTA report")
    _, data, models = controls.verified()
    results = {
        t: evaluate_target(entry, models, locks, prior["targets"][t])
        for t, entry in data.items()
    }
    save_result(
        "comparison.json",
        {
            "primary": controls.PRIMARY,
            "split_sha256": locks["split_sha256"],
            "draws": DRAWS,
            "targets": results,
        },
        directory=OUTPUT,
    )
    rows = list(records(results))
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    evaluate()
