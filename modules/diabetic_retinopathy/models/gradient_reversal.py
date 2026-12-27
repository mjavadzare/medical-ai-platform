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


def route_width(logits, grades=None):
    """Select one of five width classifiers using the source grade, for the auxiliary loss only."""
    if grades is None:
        if logits.size(1) != 3:
            raise ValueError("Missing grades for conditional width prediction")
        return logits
    if grades.shape != (len(logits),) or logits.size(1) != 15:
        raise ValueError("Expected one grade per conditional width example")
    indices = grades[:, None, None].expand(-1, 1, 3)
    return logits.reshape(-1, 5, 3).gather(1, indices).squeeze(1)


class AdversarialHead(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=64, *, grade_conditioned=False):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.grade = nn.Linear(hidden_dim, 5)
        self.width = nn.Linear(hidden_dim, 3)
        if grade_conditioned:
            # Match the pooled adversary at initialization, then let each block specialize.
            pooled = self.width
            self.width = nn.Linear(hidden_dim, 15)
            with torch.no_grad():
                self.width.weight.copy_(pooled.weight.repeat(5, 1))
                self.width.bias.copy_(pooled.bias.repeat(5))

    def forward(self, x):
        """Grading requires neither a width measurement nor the adversary."""
        return self.grade(self.project(x))

    def paired_logits(self, x, strength, *, grades=None):
        """The first half contains originals. The width target belongs to those only."""
        if len(x) % 2 or strength < 0:
            raise ValueError("Expected paired views and nonnegative reversal strength")
        z = self.project(x)
        originals = z[: len(x) // 2]
        logits = self.width(GradientReversal.apply(originals, strength))
        return self.grade(z), route_width(logits, grades)
