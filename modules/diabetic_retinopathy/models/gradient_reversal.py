"""Trainable projection for suppressing field-width information in frozen embeddings."""

import torch
from torch import nn


class GradientReversal(torch.autograd.Function):
    """Pass through features and reverse only the gradient flowing into them."""

    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


class AdversarialHead(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=64):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.grade = nn.Linear(hidden_dim, 5)
        self.width = nn.Linear(hidden_dim, 3)

    def forward(self, x):
        """Grading requires neither a width measurement nor the adversary."""
        return self.grade(self.project(x))

    def paired_logits(self, x, strength):
        """The first half contains originals. The width target belongs to those only."""
        if len(x) % 2 or strength < 0:
            raise ValueError("Expected paired views and nonnegative reversal strength")
        z = self.project(x)
        originals = z[: len(x) // 2]
        return self.grade(z), self.width(GradientReversal.apply(originals, strength))
