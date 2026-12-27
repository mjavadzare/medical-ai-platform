"""Five-grade distributions and per-view objectives for frozen features."""

import torch
import torch.nn.functional as F
from torch import nn

OBJECTIVES = ("focal", "coral", "corn", "cdf2", "cost", "ordinal", "severity", "joint")


class Coral(nn.Module):
    """Shared score and strictly ordered cutpoints, initially spaced by one."""

    def __init__(self, features):
        super().__init__()
        self.score = nn.Linear(features, 1)
        self.raw_gaps = nn.Parameter(torch.full((3,), 0.54132485))

    def thresholds(self):
        gaps = F.softplus(self.raw_gaps) + 1e-5
        cuts = F.pad(gaps.cumsum(0), (1, 0))
        return cuts - cuts.mean(), gaps

    def ranks(self, x):
        cuts, _ = self.thresholds()
        return self.score(x) - cuts

    def forward(self, x):
        cuts, gaps = self.thresholds()
        logits = self.score(x) - cuts
        # log(sigmoid(a) - sigmoid(b)) for a > b, even in saturated tails.
        yes, no = F.logsigmoid(logits), F.logsigmoid(-logits)
        middle = yes[:, :-1] + no[:, 1:] + (-torch.expm1(-gaps)).log()
        return torch.cat((no[:, :1], middle, yes[:, -1:]), 1)


class Corn(nn.Module):
    """Each success is conditional on passing all preceding thresholds."""

    def __init__(self, features):
        super().__init__()
        self.ranks = nn.Linear(features, 4)

    def forward(self, x):
        logits = self.ranks(x)
        survival = F.logsigmoid(logits).cumsum(1)
        return F.pad(survival, (1, 0)) + F.pad(F.logsigmoid(-logits), (0, 1))


def make_head(features, objective):
    if objective == "coral":
        return Coral(features)
    if objective == "corn":
        return Corn(features)
    if objective == "ce" or objective in OBJECTIVES:
        return nn.Linear(features, 5)
    raise ValueError(f"Unknown objective {objective}")


def tail_logits(logits):
    """Log odds of Y >= k, k = 1, ..., 4, from the same five logits."""
    below = logits.logcumsumexp(1)[:, :-1]
    above = logits.flip(1).logcumsumexp(1).flip(1)[:, 1:]
    return above - below


def view_losses(head, x, y, objective):
    """Return one loss per row and five logits for the paired penalty."""
    if objective == "ce":
        logits = head(x)
        return F.cross_entropy(logits, y, reduction="none"), logits

    grades = torch.arange(5, device=y.device)
    target = y[:, None] >= grades[1:]
    if objective in ("coral", "corn"):
        ranks = head.ranks(x)
        binary = F.binary_cross_entropy_with_logits(
            ranks, target.to(ranks.dtype), reduction="none"
        )
        if objective == "corn":
            eligible = y[:, None] >= grades[:-1]
            loss = (binary * eligible).sum(1) * (len(y) / eligible.sum())
        else:
            loss = binary.mean(1)
        return loss, head(x)

    logits = head(x)
    ce = F.cross_entropy(logits, y, reduction="none")
    if objective == "focal":
        loss = ce * (-torch.expm1(-ce)).square()
    elif objective == "cdf2":
        tails = logits.softmax(1)[:, 1:].flip(1).cumsum(1).flip(1)
        loss = (tails - target.to(tails.dtype)).square().sum(1)
    elif objective == "cost":
        distance = (y[:, None] - grades).abs()
        severe_miss = (y[:, None] >= 3) & (grades < 3)
        loss = ce + (logits.softmax(1) * distance * (1 + severe_miss)).sum(1) / 4
    elif objective in ("ordinal", "severity", "joint"):
        binary = F.binary_cross_entropy_with_logits(
            tail_logits(logits), target.to(logits.dtype), reduction="none"
        )
        loss = ce
        if objective != "severity":
            loss = loss + binary.mean(1)
        if objective != "ordinal":
            loss = loss + binary[:, 2]
    else:
        raise ValueError(f"Unknown objective {objective}")
    return loss, logits
