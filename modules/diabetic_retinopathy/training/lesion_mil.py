"""Weakly supervised bilateral multiple-instance severity models."""

import torch
from torch import nn
from torch.nn import functional as F

from modules.diabetic_retinopathy.training import lesion_regions as data
from modules.diabetic_retinopathy.training import risk_defer_oof as source

ARMS = {"mean512": 512, "attention224": 224, "attention512": 512, "complementary": 512}
CONFIG = {
    "arms": ARMS,
    "epochs": 32,
    "learning_rate": 0.01,
    "width": 24,
    "minimum_field": 0.25,
    "shared_weight": 4.0,
}


def bags(entry, name):
    # Patients x fields x eyes x tiles x features. Never flatten patients into folds.
    return (
        entry["x"][:, :, :, data.SIZES.index(ARMS[name])].transpose(1, 2).contiguous()
    )


def shared_misses(grades, student, expert):
    if student.shape != expert.shape or student.shape != (len(grades), 2, 5):
        raise ValueError("Unpaired source forecasts")
    return (
        (grades.amax(1, keepdim=True) >= 3)
        & (student.argmax(-1) < 3)
        & (expert.argmax(-1) < 3)
    )


class Specialist(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name not in ARMS:
            raise ValueError("Unknown specialist")
        self.attend = name != "mean512"
        width = CONFIG["width"]
        channels = data.CHANNELS - 1
        self.register_buffer("mu", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))
        self.embed = nn.Sequential(
            nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.gate = nn.Sequential(nn.Linear(width, 12), nn.Tanh(), nn.Linear(12, 1))
        self.readout = nn.Linear(width, 1)

    @torch.no_grad()
    def normalize(self, x):
        pixels = x[..., :-1][x[..., -1] >= CONFIG["minimum_field"]]
        if not len(pixels):
            raise ValueError("No usable retina")
        self.mu.copy_(pixels.mean(0))
        self.scale.copy_(pixels.std(0, unbiased=False).clamp_min(1e-5))

    def forward(self, x):
        valid = x[..., -1] >= CONFIG["minimum_field"]
        h = self.embed(((x[..., :-1] - self.mu) / self.scale).clamp(-5, 5))
        score = (
            self.gate(h).squeeze(-1) if self.attend else torch.zeros_like(x[..., -1])
        )
        weights = score.masked_fill(~valid, -1e6).softmax(-1) * valid
        pooled = (h * weights.unsqueeze(-1)).sum(-2)
        logits = self.readout(pooled).squeeze(-1)
        return logits.masked_fill(~valid.any(-1), -30), weights


def fit(x, y, missed, name, seed, epochs=CONFIG["epochs"]):
    if (
        x.shape[:3] != (len(y), 2, 2)
        or y.shape != (len(x), 2)
        or missed.shape != x.shape[:2]
        or (missed & (y.amax(1, keepdim=True) < 3)).any()
    ):
        raise ValueError("Expected two fields per patient and valid shared misses")
    torch.manual_seed(seed)
    model = Specialist(name)
    model.normalize(x)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    eyes = (y >= 3).float()[:, None, :].expand(-1, 2, -1)
    patient = eyes.amax(-1)
    weights = torch.ones_like(patient)
    if name == "complementary":
        weights[missed] = CONFIG["shared_weight"]
    for _ in range(epochs):
        logits, _ = model(x)
        eye_loss = F.binary_cross_entropy_with_logits(
            logits, eyes, reduction="none"
        ).mean(-1)
        patient_loss = F.binary_cross_entropy_with_logits(
            logits.amax(-1), patient, reduction="none"
        )
        loss = ((eye_loss + patient_loss) * weights).sum() / (2 * weights.sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(part)[0].amax(-1).sigmoid() for part in x.split(128)])


def crossfit(x, y, missed, name, seed, epochs=CONFIG["epochs"]):
    folds = source.split.folds(y)
    prob = torch.full(x.shape[:2], torch.nan)
    for fold in range(source.split.K):
        train = folds != fold
        model = fit(x[train], y[train], missed[train], name, seed, epochs)
        prob[~train] = predict(model, x[~train])
    if not prob.isfinite().all():
        raise ValueError("Missing specialist scores")
    return prob, fit(x, y, missed, name, seed, epochs)
