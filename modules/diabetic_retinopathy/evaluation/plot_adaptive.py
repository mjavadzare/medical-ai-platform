"""Compare coverage stability against the cost in candidate grades."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/adaptive_conformal"
ARMS = [
    ("lac", 0, 0),
    ("lac", 10, 0),
    ("lac", 25, 0),
    ("lac", 50, 0),
    ("lac", 100, 0),
    ("rolling", 50, 1),
    ("aci", 50, 1),
]


def draw(table, path):
    primary = table[
        (table.model == "dinov3_cls_multi_dro") & (table["sample"] == "screened")
    ]
    labels = ["APTOS", "10", "25", "50", "100", "Rolling", "ACI"]
    colors = [MUTED, TEAL, TEAL, TEAL, TEAL, ORANGE, ORANGE]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8), height_ratios=[1.32, 1])
    fig.subplots_adjust(
        left=0.075, right=0.973, top=0.76, bottom=0.21, wspace=0.17, hspace=0.21
    )
    fig.text(
        0.04,
        0.927,
        "How many grades does 90% coverage require?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.04,
        0.875,
        "DINOv3 source GroupDRO    /    Screened images    /    30 paired splits    /    LAC prediction sets",
        fontsize=12,
        color=MUTED,
    )
    for col, (site, title) in enumerate(
        [
            ("messidor2", "Messidor-2   ·   116 images per split"),
            ("ddr", "DDR   ·   115 images per split"),
        ]
    ):
        data = (
            primary[primary.target == site]
            .set_index(["method", "labels", "delay"])
            .loc[ARMS]
        )
        top, bottom = axes[:, col]
        top.set_title(title, color=INK, weight="bold", fontsize=13, pad=14)
        x = np.arange(len(data))
        for ax in [top, bottom]:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelcolor=MUTED, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e1e7ea")
            ax.axvspan(4.5, 6.5, color="#fff5ec", zorder=-5)
            ax.set_xlim(-0.5, 6.5)
            ax.set_xticks(x)
        top.tick_params(labelbottom=False)
        top.set_ylim(0.5, 1.08)
        top.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.axhline(0.9, color=INK, ls="--", lw=1.2)
        top.vlines(x, data.coverage_p10, data.coverage_p90, colors, lw=3)
        top.scatter(x, data.coverage, s=78, color=colors, edgecolors="white", zorder=4)
        bottom.set_xticks(x, labels)
        bottom.set_ylim(0, 4.25)
        bottom.set_yticks(range(5))
        bottom.bar(x, data.mean_size, color=colors, width=0.59)
        if not col:
            top.set_ylabel("Set coverage", color=INK, weight="bold")
            bottom.set_ylabel("Mean set size", color=INK, weight="bold")
        for i, (_, row) in enumerate(data.iterrows()):
            top.text(
                i,
                row.coverage_p90 + 0.023,
                f"{row.coverage:.1%}",
                ha="center",
                color=colors[i],
                weight="bold",
            )
            bottom.text(
                i,
                row.mean_size + 0.09,
                f"{row.mean_size:.2f}",
                ha="center",
                color=colors[i],
                weight="bold",
            )
    fig.text(
        0.04,
        0.105,
        "APTOS uses source thresholds. Numbers below teal bars give the local calibration sample size.",
        fontsize=11,
        color=INK,
    )
    fig.text(
        0.04,
        0.064,
        "Orange methods start with 50 local labels and receive the reference grade after each prediction.",
        fontsize=11,
        color=INK,
    )
    fig.text(
        0.04,
        0.023,
        "Dots show pooled coverage. Lines span the 10th to 90th split percentiles. The dashed line marks 90%.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(OUT / "summary.csv"), OUT / "comparison.png")
