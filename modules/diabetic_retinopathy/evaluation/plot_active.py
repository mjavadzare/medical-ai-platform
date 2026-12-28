"""Display target deviation and set size for the prespecified contrasts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/active_calibration"
ARMS = [
    ("active", 10),
    ("random", 10),
    ("active", 20),
    ("random", 20),
    ("random", 50),
    ("random", 100),
    ("aci", 50),
]


def draw(df, path):
    data = df[(df["sample"] == "screened") & (df.model == "dinov3_cls_multi_dro")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    fig.subplots_adjust(left=0.157, right=0.923, top=0.725, bottom=0.236, wspace=0.47)
    fig.text(
        0.032,
        0.906,
        "Can 20 actively chosen labels replace 50 random labels?",
        weight="bold",
        color=INK,
        fontsize=19,
    )
    fig.text(
        0.033,
        0.822,
        "Mean absolute distance from 90% coverage across 30 splits, in percentage points. Shorter bars are better.",
        fontsize=12,
        color=MUTED,
    )
    labels = [
        "Active   10",
        "Random   10",
        "Active   20",
        "Random   20",
        "Random   50",
        "Random   100",
        "ACI   50*",
    ]
    colors = [ORANGE, MUTED, ORANGE, MUTED, MUTED, MUTED, TEAL]
    y = np.arange(len(labels))
    for ax, target, title in zip(
        axes, ["messidor2", "ddr"], ["Messidor-2", "DDR"], strict=True
    ):
        tab = data[data.target == target].set_index(["method", "labels"]).loc[ARMS]
        ax.set_xlim(0, 9.8)
        ax.set_ylim(6.55, -0.6)
        ax.set_yticks(y, labels)
        ax.set_xticks(np.arange(0, 9, 2))
        ax.tick_params(length=0, labelcolor=INK, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e7ea")
        ax.set_axisbelow(True)
        ax.barh(y, tab.mean_abs_gap * 100, color=colors, height=0.56)
        ax.set_title(title, loc="left", fontsize=14, color=INK, weight="bold", pad=13)
        ax.text(
            1.06,
            1.05,
            "Grades",
            transform=ax.transAxes,
            color=INK,
            ha="center",
            weight="bold",
        )
        for i, (_, row) in enumerate(tab.iterrows()):
            ax.text(
                row.mean_abs_gap * 100 + 0.13,
                i,
                f"{row.mean_abs_gap * 100:.2f}",
                color=colors[i],
                va="center",
                weight="bold",
            )
            ax.text(
                10.39, i, f"{row.mean_size:.2f}", color=INK, va="center", ha="center"
            )
    fig.text(
        0.033,
        0.09,
        "* ACI receives a label after each prediction. The Grades column shows the mean number of candidate grades per image.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.033,
        0.042,
        "Static DINOv3 source GroupDRO   /   Screened cohorts   /   Same evaluation images for each policy within a split",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(OUT / "summary.csv"), OUT / "comparison.png")
