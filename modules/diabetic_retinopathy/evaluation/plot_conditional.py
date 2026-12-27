"""Plot matched changes after conditioning the width adversary on source grade."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

REPORTS = (
    Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/conditional"
)


def draw(data, output):
    methods = data["methods"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 6.2), sharey=True)
    fig.subplots_adjust(left=0.275, right=0.97, top=0.725, bottom=0.215, wspace=0.18)
    fig.text(
        0.033,
        0.904,
        "Does conditioning on grade reduce sensitivity to framing?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.033,
        0.835,
        "Conditional minus pooled width classifier   •   Five paired seeds   •   95% bootstrap intervals   •   Grouped v2 validation",
        fontsize=11,
        color=MUTED,
    )
    labels = []
    for prefix, recipe in (("plain", "Original"), ("paired", "Mixed + consistency")):
        for update, name in (("", "Simultaneous"), ("alt5_", "5 steps")):
            for level in ("05", "20"):
                labels.append(
                    (
                        f"cond_{update}{prefix}_grl{level}",
                        f"{recipe}   /   {name}   /   0.{level}",
                    )
                )
    for ax, (metric, title, units) in zip(
        axes,
        [
            (
                "within_hidden",
                "Within-grade width recovery",
                "Δ balanced accuracy (pp)",
            ),
            ("primary", "Probability drift", "Δ drift (pp)   /   lower is better"),
            (
                "macro_f1",
                "Grading performance",
                "Δ macro F1 × 100   /   higher is better",
            ),
        ],
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11.5, color=INK, weight="bold", pad=13)
        ax.set_xlabel(units, fontsize=9.7, color=MUTED, labelpad=8)
        ax.axvline(0, ls="--", lw=1, color="#81959f")
        ax.axhline(3.5, color="#aabcc7", lw=0.9)
        ax.tick_params(length=0, colors=MUTED, pad=7)
        for i, (arm, _) in enumerate(labels):
            row = methods[arm]
            base = methods[row["references"]["pooled"]]["mean"]
            delta = 100 * (row["mean"][metric] - base[metric])
            low, high = row["paired_delta_95"]["pooled"][metric]
            color = (
                MUTED
                if low <= 0 <= high
                else TEAL
                if (low > 0) == (metric == "macro_f1")
                else ORANGE
            )
            ax.axhline(i, zorder=0, color="#e8eef2", lw=1)
            ax.plot(
                [100 * low, 100 * high],
                [i, i],
                color=color,
                lw=2,
                solid_capstyle="round",
            )
            ax.scatter(delta, i, s=60, edgecolors="white", color=color, zorder=3)
        ax.set_yticks(range(len(labels)), [label for _, label in labels], fontsize=9.3)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.margins(x=0.07)
    fig.text(
        0.033,
        0.067,
        "Rows give the recipe, update schedule and reversal strength. Width recovery is measured by independent probes. Gray intervals include zero.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=132, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
