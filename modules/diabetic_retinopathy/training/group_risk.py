"""Training-only group weights for grade by field-width GroupDRO."""

import math

import torch

BOUNDARY = 190
GROUPS = tuple(f"grade_{g}_{size}" for g in range(5) for size in ("lt190", "ge190"))


def group_ids(y, width):
    if (
        y.ndim != 1
        or y.shape != width.shape
        or y.dtype != torch.long
        or not ((y >= 0) & (y < 5)).all()
    ):
        raise ValueError("Invalid grades or width shape")
    if not ((width > 0) & (width <= 224)).all():
        raise ValueError("Invalid field width")
    return 2 * y + (width >= BOUNDARY).long()


class GroupRisk:
    """Exponentiated ascent once per epoch, using every group even for sparse batches."""

    def __init__(self, groups, eta):
        if not math.isfinite(eta) or eta < 0:
            raise ValueError("Invalid dual step size")
        self.groups = groups
        self.counts = torch.bincount(groups, minlength=len(GROUPS))
        if len(self.counts) != len(GROUPS) or not self.counts.all():
            raise ValueError("All ten training groups must be present")
        self.eta = eta
        self.log_mass = torch.zeros_like(self.counts, dtype=torch.float64)

    @property
    def mass(self):
        return self.log_mass.softmax(0)

    def weights(self):
        # Uniform source sampling then gives sum_g q_g * mean(loss | g).
        return (len(self.groups) * self.mass / self.counts)[self.groups].float()

    @torch.no_grad()
    def update(self, losses):
        if losses.shape != self.groups.shape or not torch.isfinite(losses).all():
            raise ValueError("Need one finite training loss per source")
        risks = (
            torch.zeros_like(self.log_mass).scatter_add_(
                0, self.groups, losses.double()
            )
            / self.counts
        )
        self.log_mass = (self.log_mass + self.eta * risks).log_softmax(0)
        return risks
