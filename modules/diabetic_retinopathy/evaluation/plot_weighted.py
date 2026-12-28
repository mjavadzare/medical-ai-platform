"""Reconstruct the coverage and overlap figure from committed summary rows."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/weighted_conformal"
ARMS = [
    ("source", 0, 0, "APTOS only"),
    ("wcp_probability", 0, 100, "Probabilities"),
    ("wcp_probability_clip", 0, 100, "Probabilities, clipped"),
    ("wcp_embedding", 0, 100, "Embeddings"),
    ("wcp_embedding_clip", 0, 100, "Embeddings, clipped"),
    ("random", 20, 0, "Random 20"),
    ("active", 20, 80, "Active 20"),
    ("semicp", 20, 80, "SemiCP 20 + 80"),
    ("random", 50, 0, "Random 50"),
]


def draw(table, path):
    data = table[
        (table.model == "dinov3_cls_multi_dro") & (table["sample"] == "screened")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5))
    fig.subplots_adjust(top=0.707, left=0.178, right=0.976, bottom=0.204, wspace=0.12)
    fig.text(
        0.032,
        0.919,
        "Can reweighting APTOS restore 90% coverage?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.033,
        0.847,
        "Dots show pooled coverage. Lines span the 10th to 90th split percentiles. The dashed line marks the target.",
        color=MUTED,
        fontsize=12,
    )
    for ax, site, title in zip(
        axes, ["messidor2", "ddr"], ["Messidor-2", "DDR"], strict=True
    ):
        df = data[data.target == site].set_index(["method", "labels", "unlabeled"])
        ax.set_xlim(40, 179)
        ax.set_ylim(8.65, -0.58)
        ax.axis("off")
        ax.text(
            0,
            1.126,
            title,
            transform=ax.transAxes,
            color=INK,
            weight="bold",
            fontsize=14,
        )
        for x, label in [
            (114, "Coverage"),
            (136, "Grades"),
            (155, "All five"),
            (173, "ESS"),
        ]:
            ax.text(
                x, -0.88, label, color=MUTED, weight="bold", ha="center", fontsize=10
            )
        for x in (50, 70, 90, 100):
            ax.plot(
                [x, x],
                [-0.48, 8.43],
                color=INK if x == 90 else "#e1e7ea",
                ls="--" if x == 90 else "-",
                lw=1,
            )
            ax.text(x, 9.07, f"{x}%", color=MUTED, ha="center", fontsize=9)
        for i, (name, n, u, label) in enumerate(ARMS):
            row = df.loc[(name, n, u)]
            color = TEAL if i in (1, 2) else ORANGE if i in (3, 4) else MUTED
            if ax is axes[0]:
                ax.text(
                    39,
                    i,
                    label,
                    color=color,
                    va="center",
                    ha="right",
                    weight="bold" if i in (1, 3) else "normal",
                    fontsize=11,
                )
            ax.hlines(
                i, 100 * row.coverage_p10, 100 * row.coverage_p90, color=color, lw=3
            )
            ax.scatter(
                100 * row.coverage, i, s=70, color=color, edgecolor="white", zorder=5
            )
            for x, value in [
                (114, f"{row.coverage:.1%}"),
                (136, f"{row.mean_size:.2f}"),
                (155, f"{row.full_fraction:.1%}"),
                (173, f"{row.ess:.0f}" if pd.notna(row.ess) else "—"),
            ]:
                ax.text(x, i, value, ha="center", va="center", color=INK, fontsize=10.5)
        ax.axhline(4.5, color="#c6d0d5", lw=1)
    fig.text(
        0.033,
        0.116,
        "Weighted methods use 100 unlabeled target images. ESS is the effective sample size of 280 APTOS calibration images.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.033,
        0.068,
        "Grades is the mean set size. All five is the share of images for which the set contains every possible grade.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.033,
        0.024,
        "Static DINOv3 source GroupDRO    /    Screened images    /    30 matched splits per cohort",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(OUT / "summary.csv"), OUT / "comparison.png")
