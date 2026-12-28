"""Label-free, predict-before-update adaptation of frozen linear heads."""

import numpy as np
import torch

BATCH = 16
PRIOR = 64
ORDERS = tuple(range(101, 106))
METHODS = ("static", "mean", "diagonal", "entropy", "infomax")
STEP = 0.5
DECAY = 0.02


def stream_order(n, seed):
    if seed is None:
        return np.arange(n)
    return np.random.default_rng(seed).permutation(n)


def bias_step(logits, bias, diversity):
    """One entropy step on an intercept only, with a bounded update."""
    with torch.enable_grad():
        current = bias.detach().requires_grad_(True)
        log_p = (logits.detach() + current).log_softmax(-1)
        p = log_p.exp()
        loss = -(p * log_p).sum(-1).mean()
        if diversity:
            marginal = p.mean(0)
            loss = loss + (marginal * marginal.clamp_min(1e-30).log()).sum()
        grad = torch.autograd.grad(loss, current)[0]
    updated = (1 - DECAY) * bias - STEP * grad
    return updated / updated.norm().clamp_min(1.0)


def mean_logits(logits, source_mean):
    """Shift each batch using only earlier logits. Supports stacked streams."""
    total = torch.zeros_like(logits[..., 0, :])
    out = []
    for start in range(0, logits.shape[-2], BATCH):
        batch = logits[..., start : start + BATCH, :]
        correction = (source_mean * start - total) / (start + PRIOR)
        out.append(batch + correction.unsqueeze(-2))
        total = total + batch.sum(-2)
    return torch.cat(out, dim=-2)


@torch.no_grad()
def stream(head, x, stats, method, seed):
    """Predict in stream order and return probabilities in input row order."""
    if (
        method not in METHODS
        or x.ndim != 2
        or not len(x)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid stream or method")
    mu, sd = stats
    if (
        mu.shape != (x.size(1),)
        or sd.shape != mu.shape
        or not torch.isfinite(mu).all()
        or not torch.isfinite(sd).all()
        or (sd < 0).any()
    ):
        raise ValueError("Invalid source moments")
    order = stream_order(len(x), seed)
    ordered = x[order]
    # A fixed linear head is pointwise. No batch-dependent layers are used.
    logits = head(ordered).double()
    if method == "mean":
        logits = mean_logits(logits, head(mu).double())
    elif method == "diagonal":
        total = torch.zeros_like(mu, dtype=torch.float64)
        squares = torch.zeros_like(total)
        for start in range(0, len(x), BATCH):
            batch = ordered[start : start + BATCH].double()
            if start:
                center = total / start
                spread = (squares / start - center.square()).clamp_min(0).sqrt()
                scale = (sd / spread.clamp_min(1e-6)).clamp(0.5, 2.0)
                corrected = (batch - center) * scale + mu
                z = torch.lerp(batch, corrected, start / (start + PRIOR))
                logits[start : start + BATCH] = head(z.to(x.dtype)).double()
            total += batch.sum(0)
            squares += batch.square().sum(0)
    elif method in ("entropy", "infomax"):
        bias = torch.zeros_like(logits[0])
        for start in range(0, len(x), BATCH):
            raw = logits[start : start + BATCH].clone()
            logits[start : start + BATCH] = raw + bias
            bias = bias_step(raw, bias, method == "infomax")
    return logits.softmax(-1).numpy()[np.argsort(order)]
