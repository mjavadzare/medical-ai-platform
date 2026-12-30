"""Visualize true-zero errors and threshold tradeoffs from public aggregates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[3] / "reports/grade_zero"
SITES = ("EyePACS", "Tianjin", "ODIR*")
INK = "#193750"
TEAL = "#00766d"
RED = "#a23f26"
GOLD = "#f8cf87"


def draw():
    report = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    arms = [
        report["sites"][name.lower().rstrip("*")]["arms"]["joint"] for name in SITES
    ]
    fig = plt.figure(figsize=(12, 9))
    fig.text(
        0.04,
        0.94,
        "Where do patients with grade zero end up?",
        color=INK,
        weight="bold",
        size=21,
    )
    fig.text(
        0.04,
        0.895,
        "Joint risk KD   /   Risk-constrained referral at 20%   /   Five matched seeds",
        color=INK,
        size=12,
    )
    top = fig.add_axes((0.14, 0.64, 0.805, 0.17))
    top.set(xlim=(0, 1), ylim=(-0.5, 2.5), xticks=[])
    top.set_yticks([2, 1, 0], SITES)
    top.tick_params(length=0, pad=12, labelcolor=INK, labelsize=11)
    top.spines[:].set_visible(False)
    styles = {
        "Correct grade 0": TEAL,
        "Grade 1": INK,
        "Grade 2": GOLD,
        "Grade 3 or 4": RED,
    }
    top.legend(
        handles=[Patch(facecolor=v, label=k) for k, v in styles.items()],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.02),
        fontsize=11,
        frameon=False,
        labelcolor=INK,
    )
    for i, arm in enumerate(arms):
        row = arm["methods"]["constrained"]["confusion"][0]
        left = 0
        for color, n in zip(styles.values(), row[:3] + [sum(row[3:])], strict=True):
            w = n / sum(row)
            top.barh(2 - i, w, left=left, height=0.7, color=color)
            top.text(
                left + w / 2,
                2 - i,
                f"{w:.1%}",
                ha="center",
                va="center",
                color=INK if color == GOLD else "white",
                weight="bold",
                size=10,
            )
            left += w

    fig.text(
        0.04,
        0.56,
        "Giving grade zero more weight also increases missed disease labels",
        color=INK,
        weight="bold",
        size=15,
    )
    fig.text(
        0.04,
        0.515,
        "Shares predicted as zero as the multiplier rises. The vertical line marks the source-selected setting.",
        color=INK,
        size=11,
    )
    for i, (name, arm) in enumerate(zip(SITES, arms, strict=True)):
        ax = fig.add_axes((0.093 + 0.306 * i, 0.18, 0.244, 0.262))
        sweep = arm["sweep"]["guarded"]
        x = range(len(sweep))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce5ec")
        ax.axvline(
            list(sweep).index(str(report["factor"])), color="#96a8b5", ls="--", zorder=0
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor=INK)
        ax.set_title(name, weight="bold", color=INK, pad=11)
        ax.set(ylim=(0, 0.6), yticks=[0, 0.2, 0.4, 0.6])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xticks(x, [k + "×" for k in sweep])
        for k, color, marker, label in [
            ("zero_recall", TEAL, "o", "True grade 0"),
            ("false_zero", RED, "s", "True grades 1–4"),
        ]:
            ax.plot(
                x,
                [v[k] for v in sweep.values()],
                color=color,
                marker=marker,
                lw=2.2,
                label=label,
            )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.079),
        frameon=False,
        ncol=2,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.035,
        "* ODIR uses keyword-derived grades. Referral queues and existing grade 3–4 predictions stay fixed.",
        size=10.5,
        color=INK,
    )
    fig.savefig(ROOT / "failures.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw()
