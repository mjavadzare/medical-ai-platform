"""Fit shared field and eye classifiers plus a symmetric patient-level head."""

import torch
import torch.nn.functional as F
from torch import nn

from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.mitigation import SEEDS
from modules.diabetic_retinopathy.training.train_grl import save_result

ARMS = ("view", "mean", "attention", "joint")
CONFIG = {
    "epochs": 30,
    "batch": 32,
    "lr": 0.003,
    "weight_decay": 0.01,
    "hidden": 128,
    "version": 1,
}


class Grader(nn.Module):
    def __init__(self, dim, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown training arm")
        self.arm = arm
        width = CONFIG["hidden"]
        self.trunk = nn.Sequential(nn.Linear(dim, width), nn.GELU())
        self.eye = nn.Linear(width, 5)
        if arm in ("attention", "joint"):
            self.gate = nn.Linear(width, 1, bias=False)
        if arm == "joint":
            self.patient = nn.Linear(2 * width, 5)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:3] != (2, 2):
            raise ValueError("Expected patient by eye by field by feature")
        h = self.trunk(x)
        if self.arm == "view":
            return self.eye(h), None
        if self.arm == "mean":
            eye = h.mean(2)
        else:
            weights = self.gate(h).softmax(2)
            eye = (weights * h).sum(2)
        patient = None
        if self.arm == "joint":
            pair = torch.cat([eye.mean(1), eye.amax(1)], dim=-1)
            patient = self.patient(pair)
        return self.eye(eye), patient


def ordinal(z, y):
    p = z.softmax(-1)
    gap = (p - F.one_hot(y, 5)).cumsum(-1)[..., :4]
    return F.cross_entropy(z.reshape(-1, 5), y.reshape(-1)) + gap.square().mean()


def objective(outputs, y):
    eye, patient = outputs
    if eye.ndim == 4:
        return ordinal(eye, y.unsqueeze(-1).expand(-1, -1, 2))
    loss = ordinal(eye, y)
    return loss if patient is None else (loss + ordinal(patient, y.amax(1))) / 2


def normalize(x):
    flat = x.flatten(0, 2)
    return flat.mean(0), flat.std(0, correction=0).clamp_min(1e-6)


def fit(
    x,
    y,
    arm,
    seed,
    epochs=CONFIG["epochs"],
    *,
    criterion=objective,
    paired_batch=None,
    paired_auxiliary=None,
    epoch_end=None,
):
    if paired_auxiliary is not None and paired_batch is None:
        raise ValueError("Auxiliary supervision requires paired views")
    if y.shape != (len(x), 2) or not torch.isfinite(x).all():
        raise ValueError("Invalid patient data")
    torch.manual_seed(seed)
    model = Grader(x.shape[-1], arm)
    opt = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        for i in torch.randperm(len(x), generator=order).split(CONFIG["batch"]):
            clean = x[i]
            outputs = model(clean)
            if paired_batch is not None:
                changed = paired_batch(epoch, i)
                outputs = (outputs, model(changed))
            loss = criterion(outputs, y[i])
            if paired_auxiliary is not None:
                loss = loss + paired_auxiliary(model, i, (clean, changed), outputs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        if epoch_end is not None:
            epoch_end(model, epoch + 1)
    return model.eval()


def path(name, arm, seed):
    return data.CACHE / f"{name}_{arm}_{seed}.pt"


def restore(name, arm, seed, audit):
    saved = torch.load(path(name, arm, seed), weights_only=True, map_location="cpu")
    if saved["key"] != (name, arm, seed, CONFIG, audit):
        raise ValueError("Stale multi-view model")
    model = Grader(len(saved["mean"]), arm)
    model.load_state_dict(saved["state"])
    return model.eval(), saved["mean"], saved["scale"]


def train():
    torch.set_num_threads(1)
    records = {}
    for name in data.ENCODERS:
        audit, raw, y = data.load(name)
        mu, scale = normalize(raw)
        x = (raw - mu) / scale
        for arm in ARMS:
            for seed in SEEDS:
                model = fit(x, y, arm, seed)
                torch.save(
                    {
                        "key": (name, arm, seed, CONFIG, audit),
                        "state": model.state_dict(),
                        "mean": mu,
                        "scale": scale,
                    },
                    path(name, arm, seed),
                )
                restored, m, s = restore(name, arm, seed, audit)
                with torch.no_grad():
                    torch.testing.assert_close(
                        restored((raw - m) / s), model(x), rtol=0, atol=0
                    )
                    weights = torch.cat([p.flatten() for p in model.parameters()])
                    records[f"{name}_{arm}_{seed}"] = {
                        "parameters": weights.numel(),
                        "weights": oof.digest(weights),
                        "training_loss": float(objective(model(x), y)),
                    }
            print(name, arm, flush=True)
    save_result(
        "training.json",
        {"config": CONFIG, "audit": audit, "runs": records},
        directory=data.OUTPUT,
    )


if __name__ == "__main__":
    train()
