"""Render paired changes from the committed development results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3] / "reports" / "severe_rescue"
INK = "#19354b"
TEAL = "#077c77"
RUST = "#bd4928"
METHODS = {
    "dro": "DRO",
    "miss": "Miss-risk queue",
    "blend": "50% routing blend",
    "promote_20": "Promotion only",
    "combined": "Blend + promotion",
}


def plot():
    sites = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.6), sharex="col")
    fig.subplots_adjust(
        left=0.26, right=0.967, bottom=0.16, top=0.795, wspace=0.16, hspace=0.37
    )
    fig.text(
        0.035,
        0.931,
        "Which severe misses can a new queue recover?",
        weight="bold",
        color=INK,
        size=21,
    )
    fig.text(
        0.035,
        0.883,
        "Change from constrained referral in percentage points   /   20% sent to DINOv3   /   Lower is better",
        color=INK,
        size=12,
    )
    for i, (key, title) in enumerate(
        [("eyepacs", "EyePACS"), ("tianjin", "Tianjin"), ("odir", "ODIR*")]
    ):
        site = sites[key]
        for j, (metric, label) in enumerate(
            [
                ("severe_miss_rate", "Missed among severe cases"),
                ("overcall_rate", "Flagged among non-severe cases"),
            ]
        ):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, size=13, pad=14, color=INK, weight="bold")
            if j == 0:
                n = sum(site["counts"][3:])
                ax.text(
                    -0.64,
                    0.6,
                    title,
                    transform=ax.transAxes,
                    color=INK,
                    size=12,
                    weight="bold",
                )
                ax.text(
                    -0.64,
                    0.41,
                    f"{n} severe",
                    transform=ax.transAxes,
                    color=INK,
                    size=10,
                )
            ax.axvline(0, color="#8a98a1", lw=1)
            if j:
                ax.axvline(2, color=RUST, ls="--", lw=1.2)
            for row, name in enumerate(METHODS):
                d = site["paired_vs_constrained"][name][metric]
                point = d["delta"] * 100
                left, right = [100 * x for x in d["ci95"]]
                color = TEAL if point < 0 else RUST if point > 0 else INK
                ax.hlines(row, left, right, lw=2.1, color=color)
                ax.scatter(
                    point,
                    row,
                    color=color,
                    edgecolor="white",
                    linewidth=0.75,
                    s=53,
                    zorder=5,
                )
            ax.set_yticks(range(len(METHODS)), list(METHODS.values()) if not j else [])
            ax.set_ylim(len(METHODS) - 0.5, -0.5)
            ax.set_xlim(*((-0.4, 6.6) if j else (-9.4, 1.35)))
            ax.tick_params(length=0, labelcolor=INK, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e4e9eb")
    fig.text(
        0.035,
        0.064,
        "Dots show five-seed means. Lines show paired 95% bootstrap intervals. The dashed line marks the +2 point limit.",
        size=10.5,
        color=INK,
    )
    fig.text(
        0.035,
        0.032,
        "* ODIR uses keyword labels. The selected policy kept the original queue at all sites. Active variants are exploratory.",
        size=10.5,
        color=INK,
    )
    fig.savefig(OUT / "comparison.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
