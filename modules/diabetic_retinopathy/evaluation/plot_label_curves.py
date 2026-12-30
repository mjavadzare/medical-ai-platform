"""Plot the main-site patient learning curves from the aggregate report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports" / "label_efficient"
STYLES = [
    ("anchored", "Anchored", "#0063B2", "o"),
    ("joint", "Joint", "#C34D04", "s"),
    ("linear", "Linear", "#067E68", "^"),
    ("prototype", "Prototype", "#933882", "D"),
    ("coral", "CORAL*", "#96751A", "v"),
]


def plot():
    report = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    x = report["budgets"]
    ink = "#152C42"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.085, right=0.977, top=0.75, bottom=0.16, hspace=0.19, wspace=0.1
    )
    fig.text(
        0.04,
        0.932,
        "Grade-zero recognition with limited target data",
        fontsize=22,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.885,
        "Patient AUROC   /   Five held-out folds   /   Ten nested draws per fold   /   Frozen bilateral features",
        fontsize=12,
        color="#445969",
    )
    for i, (name, encoder) in enumerate([("dinov3", "DINOv3"), ("convnextv2", "Atto")]):
        for j, site in enumerate(["EyePACS", "Tianjin", "ODIR"]):
            ax = axes[i, j]
            block = report["sites"][site.lower()]
            run = block["encoders"][name]
            ax.set_xscale("log")
            ax.set_xticks(x, labels=x)
            ax.set_xticks([], minor=True)
            ax.set_xlim(8, 250)
            ax.set_ylim(0.43, 0.81)
            ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
            ax.tick_params(length=0, pad=6, colors=ink)
            ax.spines[:].set_visible(False)
            ax.set_facecolor("#F4F7FA")
            ax.grid(axis="y", color="#DCE5EA", lw=0.8)
            if i == 0:
                ax.set_title(
                    f"{site}   ·   n = {sum(block['counts']):,}",
                    weight="bold",
                    color=ink,
                    pad=10,
                )
            if j == 0:
                ax.set_ylabel(
                    encoder + "   /   AUROC", weight="bold", color=ink, labelpad=10
                )
            for k, label, color, marker in STYLES:
                values = [run["curves"][str(b)]["methods"][k]["auc"] for b in x]
                ax.plot(
                    x,
                    values,
                    label=label,
                    color=color,
                    marker=marker,
                    lw=2,
                    markersize=5,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                )
            for k, label, style in [
                ("source", "Zero-shot", "--"),
                ("local", "Full local", ":"),
            ]:
                ax.axhline(
                    run["reference"][k]["auc"], label=label, ls=style, color=ink, lw=1.8
                )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.032, 0.836),
        ncol=7,
        frameon=False,
        fontsize=11,
        labelcolor=ink,
    )
    fig.text(
        0.53,
        0.083,
        "Target patients per fit  (log scale)",
        ha="center",
        color=ink,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.04,
        0.029,
        "* CORAL uses unlabeled features. Full local uses every training-fold patient. ODIR grades come from keywords.",
        color="#445969",
        fontsize=10,
    )
    fig.savefig(ROOT / "curves.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
