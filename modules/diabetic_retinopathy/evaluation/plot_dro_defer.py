"""Visualize the paired primary comparison without patient data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/dro_defer"
INK = "#18354b"
TEAL = "#00756d"
RUST = "#a34322"
PANELS = [
    (
        "worst",
        "Cost in the worst severity group",
        1,
        [-0.12, -0.09, -0.06, -0.03, 0],
        4,
    ),
    ("patient_cost", "Mean cost per patient", 1, [-0.004, 0, 0.004, 0.008, 0.012], 4),
    (
        "severe_miss_rate",
        "Severe miss rate  ·  percentage points",
        100,
        [-2.5, -2, -1.5, -1, -0.5, 0],
        2,
    ),
    (
        "overcall_rate",
        "Severe overcall rate  ·  percentage points",
        100,
        [0, 0.5, 1, 1.5, 2],
        2,
    ),
]


def draw():
    report = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.8))
    fig.subplots_adjust(
        left=0.117, bottom=0.218, right=0.91, top=0.75, wspace=0.54, hspace=0.72
    )
    fig.text(
        0.036,
        0.91,
        "What changed when routing for the worst group?",
        size=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.036,
        0.855,
        "Joint risk KD   /   Group DRO minus risk-constrained referral   /   20% capacity   /   Five matched seeds",
        color=INK,
        size=12,
    )
    for ax, (metric, title, scale, ticks, decimals) in zip(
        axes.flat, PANELS, strict=True
    ):
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=13, size=12)
        ax.set_yticks([2, 1, 0], ["EyePACS", "Tianjin", "ODIR*"])
        ax.set_xticks(ticks)
        step = ticks[1] - ticks[0]
        ax.set(
            xlim=(ticks[0] - step * 0.26, ticks[-1] + step * 0.26), ylim=(-0.45, 2.45)
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelcolor=INK, labelsize=10)
        ax.grid(axis="x", color="#e4ebf0")
        ax.axvline(0, color="#8196a3", lw=1.5)
        for i, site in enumerate(("eyepacs", "tianjin", "odir")):
            point = report["sites"][site]["outcomes"][report["primary"]]["paired_20"][
                metric
            ]
            delta = point["delta"] * scale
            low, high = (x * scale for x in point["ci95"])
            color = TEAL if delta < 0 else RUST if delta > 0 else INK
            ax.hlines(2 - i, low, high, color=color, lw=2.5)
            ax.plot(delta, 2 - i, "o", color=color, ms=9, mec="white")
            label = f"{delta:+.{decimals}f}" if delta else "0"
            ax.text(
                1.04,
                2 - i,
                label,
                transform=ax.get_yaxis_transform(),
                va="center",
                size=11,
                weight="bold",
                color=color,
            )
    fig.text(
        0.036,
        0.095,
        "Lower is better. Lines show 95% paired bootstrap intervals from 2,000 draws. The vertical line marks no change.",
        size=11,
        color=INK,
    )
    fig.text(
        0.036,
        0.048,
        "* ODIR uses keyword-derived severity. Severe cases include 121 on EyePACS, 7 on Tianjin and 82 on ODIR.",
        size=11,
        color=INK,
    )
    fig.savefig(ROOT / "differences.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw()
