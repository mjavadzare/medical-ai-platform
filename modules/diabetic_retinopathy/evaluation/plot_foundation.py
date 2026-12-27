"""Render the matched comparisons from aggregate metrics only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import INK, MUTED, TEAL

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/foundation"
LABELS = {
    "resnet50": "ResNet50",
    "convnextv2": "ConvNeXt V2 Atto",
    "dinov2_cls": "DINOv2   /   CLS",
    "dinov2_patch": "DINOv2   /   patches",
    "dinov3_cls": "DINOv3   /   CLS",
    "dinov3_patch": "DINOv3   /   patches",
}
COLUMNS = {
    "baseline": "Original\nCE",
    "width": "Width\nweighting",
    "background": "Background\naugmentation",
    "consistent": "Mixed\nCE",
    "ord_paired_cost": "Mixed\ncost-sensitive",
    "ord_paired_cdf2": "Mixed\nCDF²",
    "scaled_consistent": "Mixed CE\nscaled",
}


def key(readout, recipe):
    if readout == "resnet50" and recipe != "scaled_consistent":
        return recipe
    return f"{readout}_{recipe}"


def draw(data, output):
    methods = data["methods"]
    fig = plt.figure(figsize=(13.5, 8.8))
    fig.text(
        0.04,
        0.944,
        "Frozen retinal grading benchmark",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.04,
        0.902,
        f"Grouped v2 validation    /    {data['n']} images    /    {len(data['seeds'])} seeds    /    224 × 224 input    /    Higher macro F1 is better",
        color=MUTED,
        fontsize=11,
    )
    table = fig.add_axes([0.20, 0.54, 0.77, 0.27])
    table.axis("off")
    table.set_xlim(0, 7.2)
    table.set_ylim(6, 0)
    values = np.array(
        [[methods[key(r, a)]["mean"]["macro_f1"] for a in COLUMNS] for r in LABELS]
    )
    colors = LinearSegmentedColormap.from_list(
        "benchmark", ["#f7dcc7", "#f2f6f6", "#91cec2", "#006459"]
    )
    low, high = values.min(), values.max()
    for i, label in enumerate(LABELS.values()):
        table.text(
            -0.15, i + 0.5, label, ha="right", va="center", color=INK, fontsize=11
        )
        for j, title in enumerate(COLUMNS.values()):
            x = j + (0.2 if j == 6 else 0)
            if i == 0:
                table.text(
                    x + 0.5,
                    -0.25,
                    title,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    color=INK,
                    weight="bold",
                )
            v = values[i, j]
            shade = (v - low) / max(high - low, 1e-9)
            table.add_patch(
                plt.Rectangle((x, i), 1, 1, facecolor=colors(shade), ec="white", lw=2)
            )
            table.text(
                x + 0.5,
                i + 0.5,
                f"{v:.4f}",
                ha="center",
                va="center",
                fontsize=11,
                color="white" if shade > 0.81 else INK,
                weight="bold" if v == values[:, j].max() else "normal",
            )
    fig.text(
        0.04,
        0.497,
        "Bold marks the highest mean per column. Mixed runs use consistency regularization. The last column controls feature scale.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.432,
        "Mixed CE compared with ResNet50",
        color=INK,
        fontsize=15,
        weight="bold",
    )
    for j, (metric, title, factor) in enumerate(
        [
            ("macro_f1", "Macro F1  ·  higher is better", 1),
            ("ap3", "Grade ≥3 AP  ·  higher is better", 1),
            ("primary", "Grade ≥2 drift (pp)  ·  lower is better", 100),
        ]
    ):
        ax = fig.add_axes([0.20 + j * 0.27, 0.125, 0.227, 0.23])
        ax.set_ylim(4.5, -0.5)
        ax.set_yticks(range(5), list(LABELS.values())[1:] if j == 0 else [""] * 5)
        ax.tick_params(length=0, pad=7, colors=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10, color=INK, weight="bold", pad=10)
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        for i, readout in enumerate(list(LABELS)[1:]):
            arm = methods[key(readout, "consistent")]
            effect = (
                arm["mean"][metric] - methods["consistent"]["mean"][metric]
            ) * factor
            interval = np.array(arm["paired_delta_95"]["consistent"][metric]) * factor
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f2f6f6", zorder=-1)
            ax.plot(interval, [i, i], lw=2, color=TEAL)
            ax.scatter(effect, i, color=TEAL, s=48, zorder=3)
    fig.text(
        0.04,
        0.032,
        "Dots show mean differences. Lines show paired 95% bootstrap intervals. Dashed lines mark no change. pp = percentage points.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
