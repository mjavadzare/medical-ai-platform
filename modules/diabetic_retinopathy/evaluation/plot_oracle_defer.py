"""Render the primary cost and correctness decompositions from aggregate data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[3] / "reports/oracle_defer"
INK = "#18354b"
TEAL = "#00776d"
GOLD = "#ffd28a"
SITES = ("EyePACS", "Tianjin", "ODIR*")


def stacked(ax, rows, styles, cost=False):
    ax.set_xlim(0, 0.875 if cost else 1)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0], SITES)
    ax.set_xticks([])
    ax.tick_params(length=0, pad=11, labelcolor=INK, labelsize=12)
    ax.spines[:].set_visible(False)
    handles = [Patch(facecolor=color, label=label) for _, label, color in styles]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.03),
        ncol=len(styles),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        handlelength=1,
    )
    for i, row in enumerate(rows):
        start = 0
        for key, _, color in styles:
            width = row[key] if cost else row[key] / row["patients"]
            if not width:
                continue
            ax.barh(2 - i, width, height=0.7, left=start, color=color)
            ax.text(
                start + width / 2,
                2 - i,
                f"{width:.4f}" if cost else f"{width:.1%}",
                color=INK if color == GOLD else "white",
                weight="bold",
                ha="center",
                va="center",
                size=10.5,
            )
            start += width
        if cost:
            ax.text(
                start + 0.012,
                2 - i,
                f"{start:.4f}",
                va="center",
                size=11,
                weight="bold",
                color=INK,
            )


def draw():
    record = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    blocks = [record["sites"][s.lower().rstrip("*")][record["primary"]] for s in SITES]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8.4))
    fig.subplots_adjust(left=0.135, right=0.957, top=0.73, bottom=0.16, hspace=0.85)
    fig.text(
        0.038,
        0.929,
        "How much can better referral recover?",
        color=INK,
        weight="bold",
        size=22,
    )
    fig.text(
        0.038,
        0.88,
        "Joint risk KD   /   Risk-constrained referral at 20%   /   Five matched seeds",
        color=INK,
        size=12,
    )
    fig.text(
        0.038, 0.808, "Weighted cost per patient", color=INK, weight="bold", size=14
    )
    stacked(
        axes[0],
        [b["budgets"]["20"]["methods"][record["reference"]] for b in blocks],
        [
            ("floor", "Cost with free choice", INK),
            ("workload", "Added by the 20% limit", GOLD),
            ("gap", "Recoverable by the oracle", TEAL),
        ],
        cost=True,
    )
    fig.text(
        0.038,
        0.44,
        "Which model assigned the correct grade?",
        color=INK,
        weight="bold",
        size=14,
    )
    stacked(
        axes[1],
        [b["profiles"]["all"] for b in blocks],
        [
            ("both_wrong", "Neither", INK),
            ("atto_only", "Atto only", "#6a5395"),
            ("dino_only", "DINOv3 only", TEAL),
            ("both_correct", "Both", GOLD),
        ],
    )
    fig.text(
        0.038,
        0.085,
        "The oracle sees the true grade and both predictions. It sets an optimistic bound for this pair of graders.",
        color=INK,
        size=11,
    )
    fig.text(
        0.038,
        0.044,
        "* ODIR grades come from diagnostic keywords. Tianjin includes only seven severe patients.",
        color=INK,
        size=11,
    )
    fig.savefig(ROOT / "decomposition.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw()
