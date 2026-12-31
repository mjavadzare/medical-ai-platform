"""Coarse mask segmentation and fold-local residualization of imaging proxies."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

ARMS = ("lesions", "dino_probe", "fusion", "adjusted")
CONFIG = {"epochs": 60, "lr": 0.005, "alpha": 5.0, "C": 1.0, "arms": list(ARMS)}


class RegionalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(25))
        self.register_buffer("scale", torch.ones(25))
        self.local = nn.Sequential(nn.Conv2d(25, 24, 3, padding=1), nn.SiLU())
        self.context = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 2, stride=2),
        )
        self.decode = nn.Sequential(
            nn.Conv2d(40, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 4, 1)
        )

    def forward(self, x):
        z = ((x - self.mu) / self.scale).clamp(-5, 5)
        skip = self.local(z.transpose(1, 2).reshape(-1, 25, 8, 8))
        logits = self.decode(torch.cat([skip, self.context(skip)], 1))
        return logits.flatten(2).transpose(1, 2)


def fit_mask(bank, seed, epochs=CONFIG["epochs"]):
    torch.manual_seed(seed)
    x, y = bank["x"], bank["y"].float()
    model = RegionalUNet()
    model.mu.copy_(x.mean((0, 1)))
    model.scale.copy_(x.std((0, 1)).clamp_min(1e-5))
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    freq = y.mean((0, 1))
    if not ((freq > 0) & (freq < 1)).all():
        raise ValueError("Missing lesion class")
    for _ in range(epochs):
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=((1 - freq) / freq).sqrt()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def blocks(x, dino, model):
    # Flatten only the patient and field axes. Each sample keeps two eyes.
    if x.shape[1:] != (2, 64, 25) or dino.shape[:2] != x.shape[:2]:
        raise ValueError("Unaligned eyes")
    flat = x.flatten(0, 1)
    score = torch.cat([model(v).sigmoid() for v in flat.split(256)])
    valid = flat[:, :, 24:] > 0.25
    score = score * valid
    n = valid.sum(1).clamp_min(1)
    burden = torch.cat(
        [score.sum(1) / n, score.amax(1), score.topk(5, dim=1).values.mean(1)], 1
    )
    proxy = torch.cat(
        [flat[:, :, 24:].mean(1), (flat[:, :, [1, 3, 4, 5]] * valid).sum(1) / n], 1
    )

    def bilateral(v):
        z = v.reshape(len(x), 2, -1)
        return torch.cat([z.mean(1), z.amax(1)], 1).double().numpy()

    return bilateral(burden), dino.double().mean(1).numpy(), bilateral(proxy)


def classify(inputs, y, train, test, arm):
    """Estimate nuisance directions only in training patients. Normalize block energy."""
    if arm not in ARMS or np.intersect1d(train, test).size:
        raise ValueError("Invalid arm or overlapping patients")
    lesion, dino, proxy = inputs

    def scaled(z):
        return StandardScaler().fit(z[train]).transform(z).clip(-5, 5)

    z = scaled(proxy)
    features = []
    for feat in {
        "lesions": [lesion],
        "dino_probe": [dino],
        "fusion": [lesion, dino],
        "adjusted": [lesion, dino],
    }[arm]:
        x = scaled(feat)
        if arm == "adjusted":
            reg = Ridge(alpha=CONFIG["alpha"]).fit(z[train], x[train])
            x = x - reg.predict(z)
        features.append(x / np.sqrt(x.shape[1]))
    design = np.column_stack(features)
    model = LogisticRegression(C=CONFIG["C"], max_iter=500).fit(
        design[train], y[train] >= 3
    )
    return model.predict_proba(design[test])[:, 1]


def association(scores, z):
    a = scores - scores.mean()
    b = z - z.mean(0)
    return float(
        np.max(
            np.abs(a @ b)
            / np.maximum(np.linalg.norm(a) * np.linalg.norm(b, axis=0), 1e-12)
        )
    )
