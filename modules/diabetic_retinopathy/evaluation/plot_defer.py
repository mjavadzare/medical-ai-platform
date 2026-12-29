"""Plot exploratory cost curves from aggregate records."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[3] / "reports/defer"
INK = "#132f43"
LINES = {
    "soft": ("Low confidence", "#637386", "--"),
    "student_cost": ("Learned student cost", "#914d94", ":"),
    "gain_5": ("Learned cost reduction", "#006b63", "-"),
    "direct_cost": ("Direct severity score", "#c45112", "-"),
}


def draw():
    data = json.loads((ROOT / "capacity.json").read_text(encoding="utf-8"))
    x = data["nominal_deferred_percent"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.9))
    fig.subplots_adjust(left=0.065, right=0.975, wspace=0.29, top=0.68, bottom=0.23)
    fig.text(
        0.035,
        0.912,
        "Which images should go to the teacher?",
        size=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.85,
        "System cost per image across referral budgets   /   Lower is better   /   Separate vertical scales",
        size=12,
        color=INK,
    )
    for ax, site, title in zip(
        axes,
        ("messidor2", "ddr", "aptos"),
        (
            "Messidor-2    ·    216 images",
            "DDR    ·    215 images",
            "APTOS    ·    280 images",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=11)
        ax.axvline(20, color="#adbfca", lw=1.5)
        for key, (label, color, style) in LINES.items():
            y = data["sites"][site]["cost_5"][key]
            ax.plot(x, y, lw=2.4, ls=style, color=color, label=label)
            ax.scatter(
                [20], [y[x.index(20)]], color=color, s=55, edgecolors="white", zorder=4
            )
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e2eaf0")
        ax.set_xticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.set_xlabel("Referral budget (%)", color=INK, labelpad=7)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.026, 0.826),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.079,
        "Dots mark the prespecified 20% budget. Other budgets are exploratory. Each curve averages five matched student seeds.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.035,
        0.033,
        "Predicting below 3 for a true grade of 3 or 4 costs five units. Other wrong grades cost one. The teacher can also make errors.",
        color=INK,
        fontsize=10.5,
    )
    fig.savefig(ROOT / "capacity.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    draw()
