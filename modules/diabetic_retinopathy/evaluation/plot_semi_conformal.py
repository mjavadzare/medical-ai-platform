"""Recreate the primary coverage and efficiency comparison from aggregate data."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/semi_conformal"
ARMS = [
    ("random", 20, 0, "Random 20"),
    ("active", 20, 80, "Active 20"),
    ("semicp", 20, 80, "SemiCP"),
    ("neighbors5", 20, 80, "Five neighbors"),
    ("soft_corrected", 20, 80, "Soft correction"),
    ("random", 50, 0, "Random 50"),
    ("random", 100, 0, "Random 100"),
    ("aci", 50, 0, "ACI + feedback"),
]


def draw(table, path):
    primary = table[
        (table.model == "dinov3_cls_multi_dro") & (table["sample"] == "screened")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.8))
    fig.subplots_adjust(top=0.695, left=0.16, right=0.94, bottom=0.215, wspace=0.32)
    fig.text(
        0.033,
        0.91,
        "Did 80 unlabeled predictions help calibration?",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.034,
        0.841,
        "Bars show the mean absolute gap from 90% coverage across 30 splits, in percentage points. Shorter is better.",
        color=MUTED,
        fontsize=12,
    )
    for ax, target, title in zip(
        axes, ["messidor2", "ddr"], ["Messidor-2", "DDR"], strict=True
    ):
        tab = primary[primary.target == target].set_index(
            ["method", "labels", "unlabeled"]
        )
        ax.set_ylim(7.55, -0.55)
        ax.set_xlim(0, 14.6)
        ax.axis("off")
        ax.text(
            0,
            1.12,
            title,
            transform=ax.transAxes,
            weight="bold",
            color=INK,
            fontsize=14,
        )
        for x, label in [(0, "Gap (pp)"), (10.75, "Coverage"), (13.85, "Grades")]:
            ax.text(
                x,
                -0.89,
                label,
                color=MUTED,
                fontsize=10,
                weight="bold",
                ha="center" if x else "left",
            )
        for i, (name, n, u, label) in enumerate(ARMS):
            row = tab.loc[(name, n, u)]
            color = (
                ORANGE
                if name == "semicp"
                else TEAL
                if name in ("random", "active") and n == 20
                else MUTED
            )
            if name == "semicp":
                ax.axhspan(i - 0.48, i + 0.48, color="#fff3e8")
            if ax is axes[0]:
                ax.text(
                    -0.4,
                    i,
                    label,
                    va="center",
                    ha="right",
                    color=color,
                    weight="bold" if i < 3 else "normal",
                    fontsize=11,
                )
            gap = 100 * row.mean_abs_gap
            ax.barh(i, gap, height=0.51, color=color)
            ax.text(
                gap + 0.18, i, f"{gap:.2f}", va="center", color=color, weight="bold"
            )
            ax.text(
                10.75,
                i,
                f"{row.coverage:.1%}",
                ha="center",
                va="center",
                color=INK,
                fontsize=11,
            )
            ax.text(
                13.85,
                i,
                f"{row.mean_size:.2f}",
                ha="center",
                va="center",
                color=INK,
                fontsize=11,
            )
        for y in (4.5, 6.5):
            ax.axhline(y, color="#d5dfe2", lw=0.8)
    fig.text(
        0.034,
        0.137,
        "SemiCP, five neighbors and soft correction use 20 random labels and 80 unlabeled predictions. Grades shows mean set size.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.034,
        0.088,
        "ACI starts with 50 labels and receives feedback after every prediction. Direct pseudo-labeling covered only 65.1% and 52.1%.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.034,
        0.036,
        "DINOv3 source GroupDRO    /    Screened images    /    The same evaluation images for every method within each split",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(OUT / "summary.csv"), OUT / "comparison.png")
