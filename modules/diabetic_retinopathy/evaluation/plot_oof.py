"""Draw the paired fixed-workload differences using aggregate results only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/oof"
ROWS = (
    ("oof_review_minus_uncertainty", "OOF uncertainty only"),
    ("oof_grade_minus_uncertainty", "OOF grades only"),
    ("oof_both_minus_uncertainty", "Both OOF targets"),
    ("oof_soft_minus_soft", "OOF soft vs soft"),
)
INK = "#122d43"
TEAL = "#00685f"


def draw():
    data = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.24, top=0.71, wspace=0.13)
    fig.text(
        0.035,
        0.905,
        "Does out-of-fold supervision reduce accepted errors?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.839,
        "Change in grading error at 172 accepted images per cohort  •  Percentage points, lower is better",
        fontsize=12,
        color=INK,
    )
    for ax, site, title in zip(
        axes,
        ("messidor2", "ddr"),
        ("Messidor-2   /   216 images", "DDR   /   215 images"),
        strict=True,
    ):
        ax.set_title(title, loc="left", pad=11, fontsize=13, color=INK, weight="bold")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-0.65, 3.65)
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_xticks(range(-3, 4))
        ax.set_yticks(range(3, -1, -1), [label for _, label in ROWS])
        ax.tick_params(length=0, pad=8, colors=INK, labelsize=11)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e0e9ee", lw=0.7)
        for i, (key, _) in enumerate(ROWS):
            item = data["matched_error_changes"][site][key]
            delta = item["delta"] * 100
            lo, hi = [x * 100 for x in item["ci95"]]
            color = TEAL if i == 0 else "#3f6893"
            if i == 0:
                ax.axhspan(2.55, 3.6, color="#e4f5f1", zorder=-1)
            ax.plot(
                [lo, hi], [3 - i] * 2, lw=2.7, color=color, marker="|", markersize=9
            )
            ax.scatter(delta, 3 - i, s=84, color=color, zorder=4, edgecolors="white")
            ax.text(
                delta,
                3 - i + 0.18,
                f"{delta:+.2f}",
                color=color,
                ha="center",
                weight="bold",
            )
    fig.text(
        0.035,
        0.09,
        "First three rows compare with the original uncertainty head. The primary comparison is the first row on Messidor-2.",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.035,
        0.04,
        "Dots show five-seed means. Lines show 95% paired image bootstrap intervals across 2,000 draws.",
        fontsize=10.5,
        color=INK,
    )
    fig.savefig(ROOT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
