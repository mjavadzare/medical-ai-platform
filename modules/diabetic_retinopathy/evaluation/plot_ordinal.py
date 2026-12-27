"""Plot paired differences from the published summary, without local checkpoints."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/ordinal"
LABELS = {
    "focal": "Focal",
    "coral": "CORAL",
    "corn": "CORN",
    "cdf2": "CDF²",
    "cost": "Cost-sensitive",
    "ordinal": "CE + ordinal",
    "severity": "CE + severity",
    "joint": "Joint",
}


def draw(data, output):
    models = data["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.8), sharey=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.74, bottom=0.16, wspace=0.16)
    fig.text(
        0.035,
        0.923,
        "How much does the objective change performance?",
        weight="bold",
        fontsize=19,
        color=INK,
    )
    fig.text(
        0.035,
        0.866,
        f"Grouped v2 validation   •   {data['n']} images, {data['n_ge3']} graded 3–4   •   Differences from cross-entropy with the same training views",
        color=MUTED,
        fontsize=11,
    )
    for x, color, label in [
        (0.035, ORANGE, "●  Original images"),
        (0.21, TEAL, "●  Mixed augmentation + consistency"),
    ]:
        fig.text(x, 0.81, label, color=color, weight="bold", fontsize=10)
    for ax, (metric, title, scale) in zip(
        axes,
        [
            ("mae", "Grade MAE  ·  lower is better", 1),
            ("ap3", "AP for grades 3–4  ·  higher is better", 1),
            ("drift3", "Drift for grades 3–4 (pp)  ·  lower is better", 100),
        ],
        strict=True,
    ):
        ax.set_title(title, color=INK, fontsize=10, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.set_ylim(len(LABELS) - 0.5, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=0, pad=7, colors=MUTED)
        for i, name in enumerate(LABELS):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f1f5f8", zorder=-1)
            for prefix, offset, color in (
                ("plain", -0.14, ORANGE),
                ("paired", 0.14, TEAL),
            ):
                row = models[f"ord_{prefix}_{name}"]
                ref = row["control"]
                change = row["mean"][metric] - models[ref]["mean"][metric]
                bounds = np.array(row["paired_delta_95"][ref][metric]) * scale
                ax.plot(bounds, [i + offset] * 2, color=color, lw=1.6)
                ax.scatter(change * scale, i + offset, color=color, s=32, zorder=4)
    fig.text(
        0.035,
        0.043,
        "Dots show five-seed mean changes. Lines show paired 95% bootstrap intervals. Dashed lines mark no change.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
