"""Alternating updates for the linear field-width adversary."""

import torch
from torch.nn import functional as F

from modules.diabetic_retinopathy.models.gradient_reversal import (
    GradientReversal,
    route_width,
)


def width_loss(logits, targets, weights):
    return F.cross_entropy(logits, targets, weight=weights, reduction="sum") / len(
        targets
    )


def update_adversary(
    adversary, optimizer, features, targets, weights, steps, *, grades=None
):
    """Take k steps on the same detached batch. Return with no pending gradients."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected a positive number of adversary steps")
    fixed = features.detach()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = width_loss(route_width(adversary(fixed), grades), targets, weights)
        loss.backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def alternating_logits(
    head, x, targets, weights, strength, optimizer, steps, *, grades=None
):
    """Use the updated adversary for the projection gradient, holding its weights fixed."""
    if len(x) != 2 * len(targets) or strength < 0:
        raise ValueError("Expected paired views and nonnegative strength")
    z = head.project(x)
    originals = z[: len(targets)]
    update_adversary(
        head.width, optimizer, originals, targets, weights, steps, grades=grades
    )
    # Detaching parameters keeps the input derivative. no_grad here would erase it.
    logits = F.linear(
        GradientReversal.apply(originals, strength),
        head.width.weight.detach(),
        head.width.bias.detach(),
    )
    return head.grade(z), route_width(logits, grades)


def optimizers(head, lr, weight_decay):
    task = torch.optim.AdamW(
        [*head.project.parameters(), *head.grade.parameters()],
        lr=lr,
        weight_decay=weight_decay,
    )
    domain = torch.optim.AdamW(
        head.width.parameters(), lr=lr, weight_decay=weight_decay
    )
    return task, domain
