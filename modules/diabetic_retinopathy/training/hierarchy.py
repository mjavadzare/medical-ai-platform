"""Differentiable penalties for a patient grade equal to the higher eye grade."""

import torch

ARMS = {
    "mass_01": ("mass", 0.1),
    "mass_05": ("mass", 0.5),
    "mass_10": ("mass", 1.0),
    "cdf": ("cdf", 1.0),
    "bounds": ("bounds", 1.0),
}
PRIMARY = "mass_05"


def validate(eye, patient):
    if (
        eye.ndim != 3
        or eye.shape[1:] != (2, 5)
        or not len(eye)
        or patient.shape != (len(eye), 5)
        or not torch.isfinite(eye).all()
        or not torch.isfinite(patient).all()
    ):
        raise ValueError("Expected finite left, right and patient grade logits")


def log_triples(eye, patient):
    """Log product for each allowed pair of eye grades and its required maximum."""
    grades = torch.arange(5, device=eye.device)
    maximum = torch.maximum(grades[:, None], grades[None, :])
    left, right = eye.log_softmax(-1).unbind(1)
    return left[:, :, None] + right[:, None, :] + patient.log_softmax(-1)[:, maximum]


def penalty(eye, patient, kind):
    validate(eye, patient)
    if kind == "mass":
        return -torch.logsumexp(log_triples(eye, patient), dim=(1, 2)).mean()
    left, right = eye.softmax(-1).cumsum(-1)[..., :4].unbind(1)
    target = patient.softmax(-1).cumsum(-1)[:, :4]
    if kind == "cdf":
        gap = target - left * right
    elif kind == "bounds":
        lower = (left + right - 1).clamp_min(0)
        upper = torch.minimum(left, right)
        gap = (lower - target).relu() + (target - upper).relu()
    else:
        raise ValueError("Unknown hierarchy loss")
    return gap.square().sum(-1).mean()


def decode(eye, patient):
    """Constrained MAP. Break ties in flattened left-major order."""
    validate(eye, patient)
    pair = log_triples(eye, patient).flatten(1).argmax(1)
    grades = torch.stack((pair // 5, pair % 5), dim=1)
    return grades, grades.amax(1)
