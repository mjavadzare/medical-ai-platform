"""Matched CPU training for the frozen Atto student. Only source rows enter fit."""

import torch
import torch.nn.functional as F
from torch import nn

from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation.ood_data import CACHE
from modules.diabetic_retinopathy.training.mitigation import (
    CONFIG,
    SEEDS,
    sample_weights,
)

ARMS = ("hard", "soft", "structure", "uncertainty")
VERSION = 1


class Student(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(dim, 128), nn.GELU())
        self.grade = nn.Linear(128, 5)
        self.review = nn.Linear(128, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.grade(h), self.review(h).squeeze(1).sigmoid(), h


def targets(logits):
    if logits.ndim != 3 or logits.size(2) != 5 or not torch.isfinite(logits).all():
        raise ValueError("Invalid teacher logits")
    p = logits.detach().softmax(-1).mean(0)
    return p, (logits.detach() / 2).softmax(-1).mean(0), 1 - p.max(1).values


def fit(
    arm, seed, x, y, features, logits, epochs=CONFIG["epochs"], *, review_logits=None
):
    if arm not in ARMS or not (len(x) == len(y) == len(features) == logits.size(1)):
        raise ValueError("Unexpected trial inputs")
    p, soft, score = targets(logits)
    if review_logits is not None:
        if arm != "uncertainty" or review_logits.shape != logits.shape:
            raise ValueError("Expected matched auxiliary logits")
        score = targets(review_logits)[2]
    weights = sample_weights(y, None, False)
    torch.manual_seed(seed)
    student = Student(x.size(1))
    projection = nn.Linear(128, features.size(1))
    opt = torch.optim.AdamW(
        [*student.parameters(), *projection.parameters()],
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for i in torch.randperm(len(y), generator=order).split(CONFIG["batch"]):
            z, r, h = student(x[i])
            loss = (weights[i] * F.cross_entropy(z, y[i], reduction="none")).mean()
            if arm != "hard":
                kl = F.kl_div((z / 2).log_softmax(1), soft[i], reduction="batchmean")
                loss = 0.5 * loss + 2 * kl
            if arm in ("structure", "uncertainty"):
                gap = (z.softmax(1) - p[i]).cumsum(1)[:, :-1]
                cosine = F.cosine_similarity(projection(h), features[i])
                loss = loss + gap.square().mean() + 0.2 * (1 - cosine).mean()
            if arm == "uncertainty":
                loss = loss + 4 * F.mse_loss(r, score[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
    return student.eval()


def restore(arm, seed, digest):
    record = torch.load(
        CACHE / f"student_{arm}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if record["key"] != (VERSION, arm, seed, digest, CONFIG):
        raise ValueError("Stale student checkpoint")
    model = Student(320)
    model.load_state_dict(record["state"])
    return model.eval(), record["mean"], record["scale"]


def train():
    torch.set_num_threads(1)
    digest, heads, y, big, small, _ = study.source()
    features = big["train"]
    logits = torch.stack([h(features) for h in heads])
    x = small["train"]
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1e-6)
    x = (x - mean) / scale
    CACHE.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        for seed in SEEDS:
            model = fit(arm, seed, x, y, features, logits)
            torch.save(
                {
                    "state": model.state_dict(),
                    "mean": mean,
                    "scale": scale,
                    "key": (VERSION, arm, seed, digest, CONFIG),
                },
                CACHE / f"student_{arm}_{seed}.pt",
            )
            loaded, _, _ = restore(arm, seed, digest)
            torch.testing.assert_close(model(x)[0], loaded(x)[0], rtol=0, atol=0)
            print(arm, seed, flush=True)


if __name__ == "__main__":
    train()
