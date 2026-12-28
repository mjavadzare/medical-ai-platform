"""Fit grade-conditioned framing directions on source training rows only."""

import torch

from modules.diabetic_retinopathy.training.group_risk import group_ids

TRANSFORMS = ("identity", "width", "views", "joint", "random")
RANDOM_SEED = 10


def row_basis(shifts):
    """Drop dependent or numerically null directions before projecting."""
    _, s, vt = torch.linalg.svd(shifts.double(), full_matrices=False)
    tol = s.max() * max(shifts.shape) * torch.finfo(shifts.dtype).eps
    return vt[s > tol].T.contiguous().to(shifts.dtype)


def fit_bases(train, y, width):
    x = train["original"]
    if x.ndim != 2 or len(x) != len(y) or not x.is_floating_point():
        raise ValueError("Expected one feature vector per training row")
    for view in ("original", "background", "scale"):
        if train[view].shape != x.shape or not torch.isfinite(train[view]).all():
            raise ValueError("Invalid paired features")
    groups = group_ids(y, width)
    if not torch.bincount(groups, minlength=10).all():
        raise ValueError("Every grade must occur in both width groups")
    widths, edits = [], []
    for grade in range(5):
        subset = y == grade
        widths.append(
            x[groups == 2 * grade + 1].mean(0) - x[groups == 2 * grade].mean(0)
        )
        for view in ("background", "scale"):
            edits.append((train[view][subset] - x[subset]).mean(0))
    joint = row_basis(torch.stack(widths + edits))
    noise = torch.randn(
        joint.shape, generator=torch.Generator().manual_seed(RANDOM_SEED), dtype=x.dtype
    )
    return {
        "identity": x.new_empty((x.size(1), 0)),
        "width": row_basis(torch.stack(widths)),
        "views": row_basis(torch.stack(edits)),
        "joint": joint,
        "random": torch.linalg.qr(noise, mode="reduced").Q,
    }


def project(x, basis):
    if x.ndim != 2 or basis.ndim != 2 or x.size(1) != basis.size(0):
        raise ValueError("Projection dimension mismatch")
    return x - (x @ basis) @ basis.T if basis.size(1) else x
