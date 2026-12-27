"""Render the two aggregate audit reports without access to images or weights."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPORTS = Path(__file__).resolve().parents[3] / "reports" / "shortcut_audit"
INK = "#162f44"
MUTED = "#476071"
TEAL = "#00776b"
ORANGE = "#b75219"


def draw(probe, sensitivity, output):
    if probe["split_sha256"] != sensitivity["split_sha256"]:
        raise ValueError("Audit reports use different dataset manifests")
    probes = probe["probes"]
    data = [
        probes[k]["pooled_auroc"]
        for k in ("outline_25", "bounding_box", "width", "brightness_blur")
    ] + [np.mean(probe["outline_25_shuffled_auroc"])]
    interventions = sensitivity["interventions"]
    levels = [int(key.split("_")[-1]) for key in interventions]
    results = [v["eligible"] for v in interventions.values()]
    grades = [r["grade_flips"] for r in results]
    flags = [r["flag_off_to_on"] + r["flag_on_to_off"] for r in results]
    n = sensitivity["eligible_images"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.22, top=0.69, wspace=0.36)
    fig.text(
        0.036,
        0.897,
        "APTOS  /  Shortcut learning audit",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.833,
        "Grouped v2 training data   •   Project target: grades 2–4 versus 0–1",
        fontsize=11,
        color=MUTED,
    )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4ecf0")
    left, right = axes
    left.set_title(
        f"Training probes  ·  {probe['n']:,} images",
        loc="left",
        weight="bold",
        color=INK,
        pad=14,
    )
    left.barh(range(5), data, color=[TEAL, INK, INK, INK, "#9bb0bf"], height=0.58)
    left.set_yticks(
        range(5),
        [
            "8×8 outline",
            "Bounding box",
            "Width only",
            "Brightness + blur",
            "Shuffled labels",
        ],
    )
    left.invert_yaxis()
    left.set_xlim(0, 1.09)
    left.axvline(0.5, color=MUTED, ls="--", lw=1)
    left.set_xlabel("Out-of-fold AUROC", color=MUTED, labelpad=8)
    for i, value in enumerate(data):
        left.text(value + 0.014, i, f"{value:.3f}", va="center", fontsize=10, color=INK)

    right.set_title(
        f"Legacy ResNet50  ·  {n} eligible images",
        loc="left",
        weight="bold",
        color=INK,
        pad=14,
    )
    y = np.arange(len(levels))
    for offset, counts, color, label in [
        (-0.18, grades, INK, "Grade changed"),
        (0.18, flags, ORANGE, "Referral flag changed"),
    ]:
        bars = right.barh(y + offset, counts, color=color, height=0.30, label=label)
        right.bar_label(bars, padding=4, color=INK, fontsize=10)
    right.set_yticks(y, [f"Gray {v}" for v in levels])
    right.set_xlim(0, max(1, max(grades)) * 1.16)
    right.invert_yaxis()
    right.set_xlabel("Images affected by background fill", color=MUTED, labelpad=8)
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        frameon=False,
        ncol=2,
        fontsize=9,
    )
    fig.text(
        0.036,
        0.043,
        "Dashed line = chance. Shuffled control averages 10 label permutations.",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "frame_probe.json").read_text(encoding="utf8")),
        json.loads((REPORTS / "frame_sensitivity.json").read_text(encoding="utf8")),
        REPORTS / "summary.png",
    )
