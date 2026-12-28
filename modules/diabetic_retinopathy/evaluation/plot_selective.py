"""Visualize error ranking and actual retention using committed aggregates only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/selective"
COLORS = {"confidence": TEAL, "entropy": "#5362ab", "learned": ORANGE}


def draw(data, path):
    fig, axes = plt.subplots(
        2, 2, figsize=(13, 8), gridspec_kw={"height_ratios": [2.4, 1]}
    )
    fig.subplots_adjust(
        top=0.745, left=0.105, right=0.96, bottom=0.10, hspace=0.6, wspace=0.21
    )
    fig.text(
        0.04,
        0.925,
        "Which grading errors can we flag for review?",
        color=INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.04,
        0.862,
        "DINOv3 source GroupDRO   /   Static ensemble of five heads   /   Lower curves indicate fewer errors among retained images",
        color=MUTED,
        fontsize=11,
    )
    for j, (t, title) in enumerate(
        [("messidor2", "Messidor-2"), ("ddr", "Balanced DDR")]
    ):
        top, base = axes[:, j]
        target = data["targets"][t]
        n = sum(target["audit"]["clean_grades"])
        arm = target["methods"][data["primary"]]["static"]
        top.set_title(f"{title}  ·  {n} images", weight="bold", color=INK, pad=12)
        for ax in (top, base):
            ax.tick_params(length=0, pad=6, labelcolor=MUTED)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.set_xlim(0.1, 1.01)
            ax.set_xticks([0.1, 0.25, 0.5, 0.75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        top.set_ylim(0, 0.82)
        top.grid(axis="y", color="#e1e7ea")
        top.set_xlabel("Share retained", color=INK, labelpad=7)
        if not j:
            top.set_ylabel("Exact-grade error rate", color=INK, labelpad=9)
        base.set_title(
            "Actual retention at the APTOS 80% setting",
            color=INK,
            fontsize=11,
            weight="bold",
            pad=9,
        )
        base.set_xlim(0, 1.14)
        base.set_xticks([])
        base.set_yticks([0, 1, 2], ["Confidence", "Entropy", "Learned"])
        base.set_ylim(2.6, -0.6)
        base.axvline(0.8, ls="--", lw=1.3, color=MUTED)
        for i, (name, color) in enumerate(COLORS.items()):
            rule = arm["rules"][name]
            top.plot(
                np.arange(1, n + 1) / n,
                rule["curve"],
                color=color,
                label=name.title(),
                lw=1.8,
            )
            actual = rule["transferred"]["80"]["coverage"]
            base.barh(i, actual, color=color, height=0.53)
            base.text(
                actual + 0.015,
                i,
                f"{actual:.1%}",
                va="center",
                color=INK,
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
        top.axhline(
            arm["full_error"], color=MUTED, ls="--", label="Random referral", lw=1.5
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.84),
        frameon=False,
        labelcolor=INK,
    )
    fig.text(
        0.04,
        0.035,
        "Curves start at 10% retention. Dashed lines below mark 80% retention. Thresholds were frozen on APTOS before evaluating the two cohorts.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((OUT / "comparison.json").read_text(encoding="utf-8")),
        OUT / "comparison.png",
    )
