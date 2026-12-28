"""Reproduce the three diagnostic panels from the aggregate results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/conformal"


def panels(arm):
    return [
        [
            arm["sets"][key]["90"]["set_coverage"]
            for key in ("lac", "aps", "ordinal", "mondrian")
        ],
        [
            arm["all"]["risk"],
            arm["previous"]["confidence"]["risk"],
            arm["selective"]["confidence"]["20"]["risk"],
            arm["selective"]["entropy"]["20"]["risk"],
        ],
        [
            arm["all"]["miss_fraction"],
            arm["previous"]["confidence"]["miss_fraction"],
            arm["severe"]["10"]["miss_fraction"],
            arm["severe"]["5"]["miss_fraction"],
        ],
    ]


def draw(report, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.245, top=0.665, wspace=0.22)
    fig.text(
        0.034,
        0.906,
        "How well did the APTOS thresholds transfer?",
        color=INK,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.035,
        0.821,
        "Static DINOv3 source GroupDRO   /   Five-head ensemble   /   Each panel uses a different denominator",
        color=MUTED,
        fontsize=12,
    )
    fig.text(
        0.035,
        0.748,
        "■  Messidor-2  (350 images)",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.24,
        0.748,
        "■  Balanced DDR  (250 images)",
        color=ORANGE,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.47,
        0.748,
        "Dashed lines mark the prespecified 90%, 20% and 10% targets.",
        color=MUTED,
        fontsize=11,
    )
    settings = [
        ("True grade in the set  ↑", ["LAC", "APS", "Ordinal", "Mondrian"], 0.90, 1.08),
        (
            "Errors among accepted grades  ↓",
            ["All", "Prior", "Conf.\n20%", "Entropy\n20%"],
            0.20,
            0.80,
        ),
        (
            "Misses among all severe cases  ↓",
            ["All", "Prior", "CRC\n10%", "CRC\n5%"],
            0.10,
            0.60,
        ),
    ]
    for j, (ax, (title, labels, target, limit)) in enumerate(
        zip(axes, settings, strict=True)
    ):
        ax.set_title(title, color=INK, weight="bold", fontsize=12, pad=13)
        ax.set_ylim(0, limit)
        ax.set_xticks(range(4), labels)
        ax.set_yticks([i / 10 for i in range(0, round(limit * 10) + 1, 2)])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=6, labelcolor=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7ea")
        ax.axhline(target, ls="--", color=INK, lw=1.1, zorder=1)
        for name, color, offset in (("messidor2", TEAL, -0.2), ("ddr", ORANGE, 0.2)):
            arm = report["targets"][name]["models"][report["primary"]]["static"]
            for i, v in enumerate(panels(arm)[j]):
                ax.bar(i + offset, v, width=0.36, color=color)
                ax.text(
                    i + offset,
                    v + limit * 0.018,
                    f"{v * 100:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=color,
                    weight="bold",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35},
                )
    fig.text(
        0.035,
        0.081,
        "All keeps every prediction. Prior uses the earlier confidence cutoff for 80% retention. CRC targets severe undercalls.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.034,
        "The confidence rule at 20% retained only 60 of 350 images on Messidor-2 and 98 of 250 on DDR. Referrals are simulated.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((OUT / "comparison.json").read_text(encoding="utf-8")),
        OUT / "comparison.png",
    )
