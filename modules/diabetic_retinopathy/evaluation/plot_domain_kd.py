"""Paired changes in student outcomes relative to encoder-specific training."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/domain_kd"
INK = "#18354b"
COLORS = ("#096d76", "#ac5029")


def draw():
    sites = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    fig.subplots_adjust(
        left=0.155, right=0.94, top=0.755, bottom=0.215, hspace=0.76, wspace=0.68
    )
    fig.text(
        0.034,
        0.924,
        "Distillation reduced weighted cost and increased severe overcalls",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.034,
        0.861,
        "Change from encoder-specific training   /   Five matched seeds   /   Dots show means and lines show paired 95% intervals",
        color=INK,
        fontsize=11,
    )
    panels = [
        ("patient_cost", "Cost per patient", 1),
        ("zero_recall", "Grade-zero recall (pp)", 100),
        ("severe_miss_rate", "Severe miss rate (pp)", 100),
        ("overcall_rate", "Severe overcall rate (pp)", 100),
    ]
    for ax, (metric, title, scale) in zip(axes.flat, panels, strict=True):
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e3ebef")
        ax.axvline(0, color="#637583", ls="--", lw=1)
        ax.axhline(1.5, color="#e3ebef", lw=1)
        ax.set_title(title, weight="bold", fontsize=13, color=INK, pad=10)
        ax.set(
            ylim=(-0.5, 3.5),
            yticks=[3, 2, 1, 0],
            yticklabels=[
                "EyePACS  ·  Atto",
                "With referral",
                "Tianjin  ·  Atto",
                "With referral",
            ],
        )
        ax.tick_params(length=0, pad=7, colors=INK)
        ax.margins(x=0.16)
        for j, site in enumerate(("eyepacs", "tianjin")):
            for i, method in enumerate(("atto", "patient")):
                y = 3 - 2 * j - i
                item = sites[site]["combined_minus_specific"][method][metric]
                lo, hi = item["ci95"]
                d = item["delta"] * scale
                color = COLORS[j]
                ax.plot([lo * scale, hi * scale], [y, y], color=color, lw=2)
                ax.scatter(
                    d,
                    y,
                    s=55,
                    facecolor="white" if i else color,
                    edgecolor=color,
                    lw=2,
                    zorder=3,
                )
                ax.text(
                    1.02,
                    y,
                    f"{d:+.1f}" if scale == 100 else f"{d:+.4f}",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    ha="left",
                    va="center",
                    weight="bold",
                    fontsize=10,
                )
    fig.text(
        0.034,
        0.098,
        "EyePACS has 121 severe cases among 2,288 patients. Tianjin has only 7 among 500. Referral uses DINOv3 for the top fifth.",
        color=INK,
        fontsize=10.6,
    )
    fig.text(
        0.034,
        0.052,
        "Rates use the relevant grade subgroup. Changes in percentage points (pp) are shown separately from weighted cost.",
        color=INK,
        fontsize=10.6,
    )
    fig.savefig(ROOT / "comparison.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    draw()
