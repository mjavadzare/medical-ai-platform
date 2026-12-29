"""Predict the benefit of a whole-patient referral using only Atto at routing time."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm
from modules.diabetic_retinopathy.training import defer_oof as study
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training.train_grl import save_result

ALPHA = 50.0
ARMS = ("patient", "eyes", "full")


def features(eyes, p):
    if eyes.shape != (len(p), 2, 5) or p.shape != (len(p), 5):
        raise ValueError("Expected two eyes and one patient")
    for a in (eyes, p):
        if (a < 0).any() or not np.allclose(a.sum(-1), 1):
            raise ValueError("Invalid probabilities")
    e, grade = hm.decisions(eyes, p)
    high = e.max(1)
    risk = p[:, 3:].sum(1)
    eye_risk = eyes[:, :, 3:].sum(2)
    uncertain = 1 - eyes.max(2)
    patient = np.column_stack(
        (p, grade, risk, hm.priority(p, "confidence"), hm.priority(p, "direct"))
    )
    summary = np.column_stack(
        (
            patient,
            high,
            e.min(1),
            eye_risk.max(1),
            eye_risk.min(1),
            uncertain.mean(1),
            uncertain.max(1),
        )
    )
    grade_gap = high - grade
    mass_gap = eye_risk.max(1) - risk
    # Independent-eye approximation used only as a feature.
    implied = eyes.cumsum(2)[:, :, :4].prod(1)
    distance = np.abs(implied - p.cumsum(1)[:, :4]).sum(1)
    full = np.column_stack(
        (
            summary,
            grade_gap,
            np.abs(grade_gap),
            mass_gap,
            np.abs(mass_gap),
            (high >= 3) & (grade < 3),
            (high < 3) & (grade >= 3),
            distance,
        )
    )
    return {"patient": patient, "eyes": summary, "full": full}


def gain(y, atto, dino):
    column = hm.OUTCOMES.index("patient_cost")

    def cost(pair):
        return hm.losses(y, *hm.decisions(*pair))[:, column]

    return cost(atto) - cost(dino)


def fit(x, target):
    scaler = StandardScaler()
    z = scaler.fit_transform(x)
    model = Ridge(alpha=ALPHA).fit(z, target)
    weights = model.coef_ / scaler.scale_
    record = {
        "weights": weights.tolist(),
        "bias": float(model.intercept_ - scaler.mean_ @ weights),
    }
    np.testing.assert_allclose(predict(x, record), model.predict(z), atol=1e-12)
    return record


def predict(x, record):
    return x @ np.asarray(record["weights"]) + record["bias"]


def scores(eyes, p, models):
    x = features(eyes, p)
    direct = hm.priority(p, "direct")
    high = eyes.argmax(2).max(1) >= 3
    severe = p.argmax(1) >= 3
    # Direct priority is bounded by five, so six separates the tiers.
    return {
        "confidence": hm.priority(p, "confidence"),
        "direct": direct,
        "boundary_first": direct + 6 * (high != severe),
        "eye_warning": direct + 6 * (high & ~severe),
        **{name: predict(x[name], models[name]) for name in ARMS},
    }


def train():
    record, y, outputs = study.load()
    runs = {}

    def pair(name, index):
        t = outputs[name][index].numpy()
        return t[:, :2], t[:, 2]

    for i, seed in enumerate(mv.SEEDS):
        atto, dino = (pair(name, i) for name in data.ENCODERS)
        target = gain(y, atto, dino)
        models = {k: fit(x, target) for k, x in features(*atto).items()}
        runs[str(seed)] = {
            "helped": int((target > 0).sum()),
            "harmed": int((target < 0).sum()),
            "mean_gain": float(target.mean()),
            "models": models,
        }
        print(seed, runs[str(seed)]["helped"], runs[str(seed)]["harmed"])
    save_result(
        "routers.json",
        {"crossfit": record, "alpha": ALPHA, "runs": runs},
        directory=study.OUTPUT,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        train()
