"""Plot branch sensitivity and severity discrimination from public summaries."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports" / "joint_fusion"
INK = "#142f47"
ARMS = {
    "fusion": ("Original fusion", "#61788f"),
    "consistent": ("Local consistency", "#8768af"),
    "gate": ("Learned gate", "#df903e"),
    "joint": ("Gate + consistency", "#008571"),
}


def plot():
    sites = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.7), sharey=True)
    fig.subplots_adjust(left=0.102, right=0.972, bottom=0.2, top=0.66, wspace=0.2)
    labels = ["EyePACS", "Tianjin", "ODIR"]
    main = [sites[k.lower()] for k in labels]
    y = np.arange(3)[::-1]
    for j, (ax, k, title) in enumerate(
        zip(
            axes,
            ("auroc", "local", "global", "both"),
            ("Clean AUROC", "Local only", "Global only", "Both inputs"),
            strict=True,
        )
    ):
        for i, (arm, (name, color)) in enumerate(ARMS.items()):
            values = [
                r["diagnostics"][arm]["auroc"]
                if not j
                else r["compound"][k][arm]["mae"]
                for r in main
            ]
            ax.scatter(
                values,
                y + (0.5 * 3 - i) * 0.16,
                color=color,
                s=54,
                label=name,
                zorder=3,
                edgecolor="white",
                linewidth=0.6,
            )
        ax.set_title(
            title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12
        )
        ax.set_yticks(y, labels, fontweight="bold", fontsize=11)
        ax.set_ylim(-0.49, 2.49)
        ax.grid(axis="x", color="#dfe8f0", lw=0.8)
        for border in (0.5, 1.5):
            ax.axhline(border, color="#dfe8f0", lw=0.8)
        ax.tick_params(length=0, pad=8, colors=INK)
        ax.spines[:].set_visible(False)
        if j:
            peak = max(
                r["compound"][m][arm]["mae"]
                for r in main
                for m in ("local", "global", "both")
                for arm in ARMS
            )
            ax.set_xlim(-peak * 0.045, peak * 1.1)
            ax.set_xlabel("Absolute score change", color=INK, labelpad=8)
        else:
            ax.margins(x=0.14)
            ax.set_xlabel("Severe case ranking", color=INK, labelpad=8)
    fig.text(
        0.026,
        0.91,
        "Patient-level ranking and sensitivity to acquisition changes",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.026,
        0.85,
        "Higher AUROC indicates better ranking. Smaller changes indicate more stable scores under simulated color, blur and compression shifts.",
        fontsize=11,
        color=INK,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.015, 0.81),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.026,
        0.035,
        "Five seeds   /   AUROC on full development screens   /   Paired stress tests on 64 patients per site   /   Tianjin has 7 severe cases   /   ODIR uses proxy grades",
        color=INK,
        fontsize=10,
    )
    fig.savefig(ROOT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
