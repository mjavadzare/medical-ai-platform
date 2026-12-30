"""Distill cross-fitted consensus, ordinal risks, uncertainty and feature relations."""

from functools import partial

import torch
import torch.nn.functional as F

from modules.diabetic_retinopathy.training import domain_teacher as teacher
from modules.diabetic_retinopathy.training import encoder_specific as prior
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, train_robust
from modules.diabetic_retinopathy.training.train_grl import save_result

PRIMARY = "combined"
ARMS = (
    "hard_ordinal",
    "clean_soft",
    "consensus",
    "feature",
    "ordinal",
    "uncertainty",
    PRIMARY,
)
CONFIG = {
    "temperature": 2.0,
    "thresholds": [2, 1, 2, 1],
    "ordinal": 2.0,
    "feature": 1.0,
    "uncertainty": 1.0,
    "arms": list(ARMS),
    "baseline": prior.CONFIG,
}


def targets(logits, arm, y):
    if arm not in ARMS:
        raise ValueError("Unknown student")
    if arm == "hard_ordinal":
        labels = torch.cat([y, y.amax(1, keepdim=True)], dim=1)
        return None, F.one_hot(labels, 5).float()
    z = logits.detach()
    if arm == "clean_soft":
        z = z[:, :1]
    return (z / CONFIG["temperature"]).softmax(-1).mean(1), z.softmax(-1).mean(1)


def similarity(x):
    h = F.normalize(x - x.mean(0), dim=1)
    return h @ h.T


def threshold_loss(p, q):
    weights = p.new_tensor(CONFIG["thresholds"])
    gaps = (p - q).cumsum(-1)[..., :4]
    return (weights * gaps.square()).sum(-1) / weights.sum()


def output_loss(outputs, arm, soft, probs):
    eyes, patient = outputs
    z = torch.cat((eyes, patient[:, None]), 1)
    p = z.softmax(-1)
    loss = torch.zeros_like(p[..., 0])
    if soft is not None:
        t = CONFIG["temperature"]
        loss = F.kl_div((z / t).log_softmax(-1), soft, reduction="none").sum(-1) * t**2
    if arm in ("ordinal", "hard_ordinal", PRIMARY):
        loss = loss + CONFIG["ordinal"] * threshold_loss(p, probs)
    if arm in ("uncertainty", PRIMARY):
        loss = loss + CONFIG["uncertainty"] * (p.amax(-1) - probs.amax(-1)).square()
    return (loss[:, :2].mean() + loss[:, 2].mean()) / 2


def auxiliary(model, i, images, outputs, *, arm, soft, probs, features):
    q = None if soft is None else soft[i]
    value = sum(output_loss(z, arm, q, probs[i]) for z in outputs) / 2
    if arm in ("feature", PRIMARY):
        # Backbone feature axes are common across folds. The fitted heads are not.
        target = similarity(features[i])
        for x in images:
            hidden = model.trunk(x).mean((1, 2))
            value = (
                value + CONFIG["feature"] * F.mse_loss(similarity(hidden), target) / 2
            )
    return value


def fit(
    x,
    aug,
    y,
    logits,
    features,
    arm,
    seed,
    epochs=mv.CONFIG["epochs"],
    *,
    constraint=None,
):
    if (
        logits.shape != (len(y), len(teacher.VIEWS), 3, 5)
        or features.ndim != 2
        or len(features) != len(y)
        or aug.shape != (len(teacher.VIEWS) - 1, *x.shape)
        or any(not t.isfinite().all() for t in (aug, logits, features))
    ):
        raise ValueError("Mismatched or invalid training tensors")
    soft, probs = targets(logits, arm, y)

    def extra(model, i, images, outputs):
        base = auxiliary(
            model,
            i,
            images,
            outputs,
            arm=arm,
            soft=soft,
            probs=probs,
            features=features.detach(),
        )
        if constraint is None:
            return base
        return base + constraint.penalty(i, outputs)

    return mv.fit(
        x,
        y,
        "joint",
        seed,
        epochs,
        criterion=partial(train_robust.objective, weight=0),
        paired_batch=partial(prior.select, aug, "frame"),
        paired_auxiliary=extra,
        epoch_end=constraint.epoch_end if constraint is not None else None,
    )


def load():
    report = oof.study.read(teacher.OUTPUT / "training.json")
    if report["config"] != CONFIG or report["teacher"] != oof.study.read(
        teacher.OUTPUT / "teacher.json"
    ):
        raise ValueError("Stale student training")
    heads = {}
    for seed in mv.SEEDS:
        for arm in ARMS:
            key = f"{arm}_{seed}"
            state = torch.load(
                teacher.CACHE / (key + ".pt"), map_location="cpu", weights_only=True
            )
            model = mv.Grader(len(state["mean"]), "joint")
            model.load_state_dict(state["weights"])
            triple = model.eval(), state["mean"], state["scale"]
            if train_robust.fingerprint(*triple) != report["runs"][key]:
                raise ValueError("Changed student")
            heads[arm, seed, "convnextv2"] = triple
    return heads


def train():
    key, x, aug, y = teacher.inputs("convnextv2")
    other, big, variants, labels = teacher.inputs("dinov3")
    if key != other or not torch.equal(y, labels):
        raise ValueError("Unaligned source cohorts")
    source, z = teacher.load(key, len(y))
    features = torch.cat([big[None], variants]).mean((0, 2, 3))
    mu, scale = mv.normalize(x)
    x, aug = (x - mu) / scale, (aug - mu) / scale
    baseline = prior.load()
    runs = {}
    for j, seed in enumerate(mv.SEEDS):
        replay = prior.fit(x, aug, y, "frame", seed)
        if train_robust.fingerprint(replay, mu, scale) != train_robust.fingerprint(
            *baseline["frame", seed, "convnextv2"]
        ):
            raise ValueError("Failed to reproduce frame control")
        for arm in ARMS:
            model = fit(x, aug, y, z[j], features, arm, seed)
            name = f"{arm}_{seed}"
            runs[name] = train_robust.fingerprint(model, mu, scale)
            torch.save(
                {"weights": model.state_dict(), "mean": mu, "scale": scale},
                teacher.CACHE / (name + ".pt"),
            )
        print("Students", seed, flush=True)
    save_result(
        "training.json",
        {
            "teacher": source,
            "config": CONFIG,
            "replayed": len(mv.SEEDS),
            "features": oof.digest(features),
            "runs": runs,
        },
        directory=teacher.OUTPUT,
    )
    load()


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
