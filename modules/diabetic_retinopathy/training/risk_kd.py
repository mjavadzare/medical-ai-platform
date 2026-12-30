"""Constrain the patient decision during paired, source-only distillation."""

import torch

from modules.diabetic_retinopathy.training import domain_kd as kd
from modules.diabetic_retinopathy.training import multiview as mv
from modules.diabetic_retinopathy.training import oof, train_robust
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = kd.teacher.OUTPUT.parent / "risk_kd"
CACHE = kd.teacher.CACHE.parent / "risk_kd"
PRIMARY = "joint"
# Multipliers of the seed-matched training risk, in overcall and miss order.
LIMITS = {
    "fixed": [None, None],
    "overcall": [0.8, None],
    PRIMARY: [0.8, 1.0],
    "tight": [0.6, 1.0],
    "brier": [0.8, 1.0],
}
WEIGHTS = {"clean": 0.5, "geometry": 1 / 3, "resolution": 1 / 6}
CONFIG = {
    "limits": LIMITS,
    "weights": WEIGHTS,
    "warmup": 10,
    "step": 5.0,
    "maximum": 10.0,
    "baseline": kd.CONFIG,
    "primary": PRIMARY,
}


def severe(z):
    return (z[..., 3:].amax(-1) - z[..., :3].amax(-1)).sigmoid()


def group_errors(score, high):
    return torch.stack((score * (~high), (1 - score) * high), dim=-1)


def update(dual, risks, limits, arm):
    if arm == "fixed":
        return dual.new_tensor([1.0, 0.0])
    active = dual.new_tensor([v is not None for v in LIMITS[arm]])
    return active * (dual + CONFIG["step"] * (risks - limits)).clamp(
        0, CONFIG["maximum"]
    )


class Constraint:
    def __init__(self, x, aug, y, reference, arm):
        self.high = y.amax(1) >= 3
        if not self.high.any() or self.high.all():
            raise ValueError("Both severity groups required")
        self.freq = torch.stack((~self.high, self.high), 1).float().mean(0)
        self.arm = arm
        self.views = [
            (weight, x if name == "clean" else aug[kd.teacher.VIEWS.index(name) - 1])
            for name, weight in WEIGHTS.items()
        ]
        self.reference = self.measure(reference)
        self.limits = self.reference * self.reference.new_tensor(
            [v or 0 for v in LIMITS[arm]]
        )
        self.dual = torch.zeros_like(self.reference)
        self.trace = []

    @torch.no_grad()
    def measure(self, model):
        scores = sum(weight * severe(model(x)[1]) for weight, x in self.views)
        return group_errors(scores, self.high).mean(0) / self.freq

    def penalty(self, indices, outputs):
        if len(self.trace) < CONFIG["warmup"]:
            return 0.0
        high = self.high[indices]
        logits = torch.stack([p for _, p in outputs])
        errors = group_errors(severe(logits), high)
        # Population group proportions keep the estimator defined for pure batches.
        value = (errors.mean((0, 1)) / self.freq) @ self.dual
        if self.arm == "brier":
            probability = logits.softmax(-1)[..., 3:].sum(-1)
            value = value + (probability - high.float()).square().mean()
        return value

    @torch.no_grad()
    def epoch_end(self, model, epoch):
        if epoch != len(self.trace) + 1:
            raise ValueError("Missing or repeated epoch")
        risks = self.measure(model)
        if not torch.isfinite(risks).all():
            raise ValueError("Nonfinite training risk")
        self.trace.append({"risks": risks.tolist(), "multipliers": self.dual.tolist()})
        if epoch >= CONFIG["warmup"]:
            self.dual = update(self.dual, risks, self.limits, self.arm)

    def report(self):
        limits = [
            None if v is None else float(self.limits[i])
            for i, v in enumerate(LIMITS[self.arm])
        ]
        final = self.trace[-1]["risks"]
        return {
            "reference": self.reference.tolist(),
            "limits": limits,
            "met": [
                None if limit is None else risk <= limit
                for risk, limit in zip(final, limits, strict=True)
            ],
            "epochs": self.trace,
        }


def load():
    report = oof.study.read(OUTPUT / "training.json")
    previous = oof.study.read(kd.teacher.OUTPUT / "training.json")
    if (
        report["config"] != CONFIG
        or report["reference"] != previous["runs"]
        or report["teacher"] != previous["teacher"]["logits"]
    ):
        raise ValueError("Stale risk training record")
    models = {}
    for arm in LIMITS:
        for seed in mv.SEEDS:
            key = f"{arm}_{seed}"
            state = torch.load(
                CACHE / (key + ".pt"), weights_only=True, map_location="cpu"
            )
            model = mv.Grader(len(state["mean"]), "joint")
            model.load_state_dict(state["weights"])
            triple = model.eval(), state["mean"], state["scale"]
            if train_robust.fingerprint(*triple) != report["runs"][key]["fingerprint"]:
                raise ValueError("Changed constrained grader")
            models[arm, seed, "convnextv2"] = triple
    return models


def train():
    key, x, aug, y = kd.teacher.inputs("convnextv2")
    other, big, variants, labels = kd.teacher.inputs("dinov3")
    if key != other or not torch.equal(y, labels):
        raise ValueError("Unaligned training patients")
    source, z = kd.teacher.load(key, len(y))
    features = torch.cat([big[None], variants]).mean((0, 2, 3))
    previous = oof.study.read(kd.teacher.OUTPUT / "training.json")
    if previous["teacher"] != source or previous["features"] != oof.digest(features):
        raise ValueError("Changed source targets")
    mu, scale = mv.normalize(x)
    x, aug = (x - mu) / scale, (aug - mu) / scale
    CACHE.mkdir(parents=True, exist_ok=True)
    runs = {}
    for j, seed in enumerate(mv.SEEDS):
        args = (x, aug, y, z[j], features, kd.PRIMARY, seed)
        reference = kd.fit(*args)
        if (
            train_robust.fingerprint(reference, mu, scale)
            != previous["runs"][f"{kd.PRIMARY}_{seed}"]
        ):
            raise ValueError("Changed combined replay")
        for arm in LIMITS:
            risk = Constraint(x, aug, y, reference, arm)
            model = kd.fit(*args, constraint=risk)
            name = f"{arm}_{seed}"
            runs[name] = {
                "fingerprint": train_robust.fingerprint(model, mu, scale),
                **risk.report(),
            }
            torch.save(
                {"weights": model.state_dict(), "mean": mu, "scale": scale},
                CACHE / (name + ".pt"),
            )
        print("Finished seed", seed, flush=True)
    save_result(
        "training.json",
        {
            "config": CONFIG,
            "reference": previous["runs"],
            "teacher": source["logits"],
            "runs": runs,
        },
        directory=OUTPUT,
    )
    load()


if __name__ == "__main__":
    torch.set_num_threads(1)
    train()
