"""Visualize prespecified paired differences from the public aggregates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUTPUT = Path(__file__).resolve().parents[3] / "reports/multisource"


def label(name):
    if name.endswith("_multi_dro"):
        return "Source GroupDRO"
    if name.endswith("_multi_pool"):
        return "Pooled"
    if name.endswith("_multi_equal"):
        return "Equal weights"
    if name.endswith("_multi_mix"):
        return "Interpolation"
    return "Width GroupDRO" if name.endswith("_05") else "Baseline"


def draw(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 7.3))
    fig.subplots_adjust(left=0.375, right=0.975, bottom=0.16, top=0.76, wspace=0.12)
    fig.text(
        0.03,
        0.91,
        "How much does multi-source training change grading?",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.03,
        0.85,
        "Change in five-grade macro F1     /     First method minus second     /     95% paired bootstrap intervals",
        fontsize=12,
        color=MUTED,
    )
    for j, (target, title) in enumerate(
        [
            ("messidor2", "Messidor-2   ·   350 images"),
            ("ddr", "DDR   ·   250 grade-balanced images"),
        ]
    ):
        ax = axes[j]
        rows = results["targets"][target]["contrasts"]
        ax.set_title(title, color=INK, weight="bold", fontsize=13, pad=14)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(-0.07, 0.28)
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks([])
        ax.tick_params(length=0, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
        for i, c in enumerate(rows):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f1f5f7", zorder=-2)
            if i in (2, 4, 7):
                ax.axhline(i - 0.5, color="#cad6df", lw=0.9)
            a, b = c["candidate"], c["reference"]
            is_res = a.startswith("resnet50")
            color = ORANGE if is_res else TEAL
            primary = [a, b] == results["primary"]
            if not j:
                ax.text(
                    -1.205,
                    i,
                    "ResNet50" if is_res else "DINOv3 CLS",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    weight="bold",
                    color=color,
                    fontsize=10,
                )
                ax.text(
                    -0.04,
                    i,
                    f"{label(a)}  −  {label(b)}",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    weight="bold" if primary else "normal",
                    color=INK,
                    fontsize=10,
                )
            v = c["delta"]["macro_f1"]
            lo, hi = c["interval_95"]["macro_f1"]
            ax.plot([lo, hi], [i, i], color=color, lw=2.3)
            ax.scatter(
                v, i, color=color, marker="D" if primary else "o", s=52, zorder=4
            )
            ax.text(
                0.276,
                i,
                f"{v:+.3f}",
                ha="right",
                va="center",
                weight="bold",
                color=INK,
                fontsize=10,
            )
    fig.text(
        0.03,
        0.048,
        "Diamond marks the ResNet50 comparison. The primary endpoint is on Messidor-2. Intervals use 1,000 paired draws and five matched seeds.",
        fontsize=11,
        color=MUTED,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8")),
        OUTPUT / "comparison.png",
    )
