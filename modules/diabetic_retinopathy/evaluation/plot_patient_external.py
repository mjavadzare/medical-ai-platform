"""Paired external contrasts, drawn from aggregate results only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[3] / "reports/patient_external"
INK = "#153247"
ROWS = {
    "direct": "Direct severity",
    "confidence": "Low confidence",
    "full": "Full disagreement",
    "eyes": "Eye summaries",
}


def draw():
    result = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))[
        "cohorts"
    ]["eyepacs"]
    n = result["sample"]["patients"]
    severe = sum(result["sample"]["patient_grades"][3:])
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.4))
    fig.subplots_adjust(left=0.244, right=0.96, top=0.71, bottom=0.22, wspace=0.19)
    fig.text(
        0.04,
        0.895,
        "Patient-only referral on EyePACS",
        color=INK,
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.04,
        0.83,
        f"{n:,} patients   /   {severe} severe   /   {result['budget']} referred to DINOv3   /   One image per eye",
        fontsize=12,
        color=INK,
    )
    fig.text(0.04, 0.739, "Comparator", color=INK, weight="bold", fontsize=12)
    for ax, key, title, scale, places in zip(
        axes,
        ("patient_cost", "patient_misses"),
        ("Change in cost per patient", "Change in misses per 1,000 patients"),
        (1, 1000),
        (4, 1),
        strict=True,
    ):
        ax.set_title(title, color=INK, fontsize=12, weight="bold", pad=13)
        ax.spines[:].set_visible(False)
        ax.set(ylim=(-0.4, 3.62), yticks=[])
        ax.tick_params(length=0, colors=INK)
        ax.axvline(0, color="#6a8296", lw=1.3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", color="#e2e9ed")
        limit = 0
        for i, (name, label) in enumerate(ROWS.items()):
            y = 3 - i
            color = "#a43e21" if i == 0 else "#006f68"
            if ax is axes[0]:
                ax.text(
                    -0.57,
                    y,
                    label,
                    transform=ax.get_yaxis_transform(),
                    color=INK,
                    weight="bold",
                    fontsize=12,
                    va="center",
                )
                if i == 0:
                    ax.text(
                        -0.57,
                        y - 0.31,
                        "Primary comparison",
                        transform=ax.get_yaxis_transform(),
                        color=color,
                        fontsize=10,
                    )
            item = result["paired_patient_minus"][name][key]
            point = item["delta"] * scale
            lo, hi = [v * scale for v in item["ci95"]]
            limit = max(limit, abs(lo), abs(hi), abs(point))
            ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round")
            ax.scatter(point, y, color=color, edgecolors="white", s=115, zorder=3)
            label = (
                f"{point:+z.{places}f}   [{lo:z.{places}f}, {hi:z.{places}f}]".replace(
                    "-", "−"
                )
            )
            ax.text(
                0,
                y + 0.205,
                label,
                ha="center",
                color=color,
                weight="bold",
                fontsize=11,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
        ax.set_xlim(-limit * 1.08, limit * 1.08)
    fig.text(
        0.04,
        0.10,
        "Differences are patient-only minus the named comparator. Negative values favor patient-only.",
        fontsize=11,
        color=INK,
    )
    fig.text(
        0.04,
        0.047,
        "Brackets show paired 95% intervals from 2,000 patient resamples with reranking, averaged over five matched seeds.",
        fontsize=10,
        color=INK,
    )
    fig.savefig(ROOT / "comparison.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw()
