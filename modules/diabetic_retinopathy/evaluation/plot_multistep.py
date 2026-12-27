"""Render paired five-step minus one-step changes without images or checkpoints."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/multistep"
LABELS = {
    "plain_grl05": "Original   /   0.05",
    "plain_grl20": "Original   /   0.20",
    "paired_grl05": "Mixed + consistency   /   0.05",
    "paired_grl20": "Mixed + consistency   /   0.20",
}


def draw(data, output):
    methods = data["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.95), sharey=True)
    fig.subplots_adjust(left=0.224, right=0.97, top=0.658, bottom=0.25, wspace=0.19)
    fig.text(
        0.036,
        0.89,
        "What changed with five adversary steps instead of one?",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.036,
        0.806,
        f"APTOS   /   Grouped v2 validation   •   {data['n']} images   •   Five matched seeds   •   Differences in percentage points with paired 95% bootstrap intervals",
        color=MUTED,
        fontsize=10.6,
    )
    for ax, (metric, title) in zip(
        axes,
        [
            ("hidden_probe", "Width recovery"),
            ("probe_gap", "Probe–adversary gap"),
            ("primary", "Probability drift"),
        ],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, color=INK, loc="left", weight="bold", pad=12)
        ax.tick_params(length=0, colors=MUTED, pad=7)
        ax.axvline(0, color="#81959f", lw=1, ls="--")
        for i, suffix in enumerate(LABELS):
            result = methods[f"alt5_{suffix}"]
            before = methods[result["references"]["one"]]["mean"][metric]
            delta = 100 * (result["mean"][metric] - before)
            lower, upper = result["paired_delta_95"]["one"][metric]
            color = TEAL if upper < 0 else ORANGE if lower > 0 else MUTED
            ax.axhline(i, color="#e6edf2", zorder=0)
            ax.plot(
                [100 * lower, 100 * upper],
                [i, i],
                color=color,
                lw=2.3,
                solid_capstyle="round",
            )
            ax.scatter(delta, i, s=66, color=color, edgecolors="white", zorder=3)
            ax.annotate(
                f"{delta:+.2f}",
                (delta, i),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=color,
                weight="bold",
            )
        ax.set_yticks(range(4), list(LABELS.values()))
        ax.set_ylim(3.48, -0.7)
        ax.margins(x=0.12)
    fig.text(
        0.036,
        0.097,
        "Each row holds the recipe and reversal strength fixed. Negative values mean the measure fell. Axis ranges differ across panels.",
        fontsize=10.2,
        color=INK,
    )
    fig.text(
        0.036,
        0.043,
        "Width recovery uses an independent probe on hidden features. The gap is its absolute accuracy difference from the training adversary.",
        fontsize=10.2,
        color=MUTED,
    )
    fig.savefig(output, dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
