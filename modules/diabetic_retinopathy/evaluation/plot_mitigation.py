"""Render paired changes from aggregate validation results only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import INK, MUTED, TEAL

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation"
LABELS = {
    "width": "Width weights",
    "background": "Background",
    "scale": "Scale",
    "mixed": "Mixed",
    "consistent": "Mixed + consistency",
}


def draw(data, output):
    methods = data["methods"]
    base = methods["baseline"]["mean"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.195, right=0.97, bottom=0.24, top=0.68, wspace=0.2)
    fig.text(
        0.036,
        0.895,
        "APTOS  /  Changes from the frozen ResNet50 baseline",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.82,
        f"Grouped v2 validation   •   {data['n']} images   •   Five matched training seeds   •   Horizontal lines show paired 95% bootstrap intervals",
        fontsize=10.5,
        color=MUTED,
    )
    names = list(LABELS)
    for ax, (metric, label, caption) in zip(
        axes,
        [
            ("macro_f1", "Clean macro F1", "Δ F1 × 100   /   higher is better"),
            ("gray_96", "Background sensitivity", "Δ drift (pp)   /   lower is better"),
            ("scale", "Scale sensitivity", "Δ drift (pp)   /   lower is better"),
        ],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, pad=7)
        ax.set_title(label, loc="left", color=INK, weight="bold", pad=12)
        ax.set_xlabel(caption, color=MUTED, labelpad=9, fontsize=10)
        ax.axvline(0, color="#92a6b0", ls="--", lw=1)
        for i, name in enumerate(names):
            row = methods[name]
            point = (row["mean"][metric] - base[metric]) * 100
            lower, upper = row["paired_delta_95"][metric]
            color = TEAL if name == data["selection"] else INK
            ax.axhline(i, color="#e6edf2", zorder=0, lw=0.9)
            ax.plot(
                [100 * lower, 100 * upper],
                [i, i],
                color=color,
                lw=2,
                solid_capstyle="round",
            )
            ax.scatter(
                point, i, color=color, s=64, edgecolors="white", linewidths=1, zorder=3
            )
        ax.set_yticks(range(len(names)), [LABELS[k] for k in names])
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.margins(x=0.1)
    for tick, name in zip(axes[0].get_yticklabels(), names, strict=True):
        if name == data["selection"]:
            tick.set_color(TEAL)
            tick.set_weight("bold")
    caption = "Selected on validation: " + LABELS.get(data["selection"], "Baseline")
    fig.text(
        0.036,
        0.042,
        caption
        + f"     •     Gray 96 on {data['eligible']} eligible images     •     196 px scale on all images     •     pp = percentage points",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
