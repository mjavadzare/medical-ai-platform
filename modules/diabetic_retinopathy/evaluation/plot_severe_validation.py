"""Show point estimates, one-sided upper limits and the research targets."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[3] / "reports" / "severe_validation"


def plot():
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    data = report["sites"]["severe"]
    n = sum(data["counts"])
    seeds = [report["primary_seed"], *report["active_seeds"]]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    fig.subplots_adjust(left=0.155, right=0.973, top=0.69, bottom=0.26, wspace=0.13)
    ink = "#18354A"
    fig.text(
        0.032,
        0.91,
        "How high could severe-case risk be?",
        size=22,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.032,
        0.837,
        f"EyePACS   /   {n:,} screened severe patients   /   Fixed referral thresholds   /   One observation per patient per policy",
        size=12,
        color=ink,
    )
    for j, (key, title) in enumerate(
        [
            ("zero", "Final grade zero"),
            ("miss", "Final grade below 3"),
            ("added", "Additional grade zeros"),
        ]
    ):
        ax = axes[j]
        ax.set_title(title, pad=13, weight="bold", color=ink)
        ax.set_facecolor("#F3F6F9")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_ylim(-0.6, 2.67)
        ax.set_yticks(
            [2, 1, 0],
            labels=["10   /   Reference", "40   /   Projected", "50   /   Agreement"]
            if j == 0
            else [""] * 3,
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1 if j == 2 else 0))
        ax.locator_params(axis="x", nbins=5)
        points = [data["runs"][str(seed)]["risk"]["endpoints"][key] for seed in seeds]
        limit = points[0]["limit"]
        maximum = max([limit] + [p["upper"] for p in points])
        ax.set_xlim(-0.06 * maximum, maximum * 1.3)
        ax.axvline(limit, ls="--", lw=1.4, color="#68788A")
        ax.set_xlabel(f"Research limit {limit:.0%}", color=ink, labelpad=8)
        for i, p in enumerate(points):
            y = 2 - i
            value, bound = p["rate"], p["upper"]
            color = "#067769" if p["passes"] else "#B44916"
            ax.plot([value, bound], [y, y], lw=2.2, color=color)
            ax.plot(bound, y, "|", ms=13, mew=2.2, color=color)
            ax.scatter(value, y, s=48, color=color, zorder=4)
            ax.text(
                max(0.21 * maximum, (value + bound) / 2),
                y + 0.22,
                f"{value:.2%}   /   {bound:.2%}",
                ha="center",
                color=color,
                weight="bold",
                fontsize=10,
            )
    fig.text(
        0.032,
        0.096,
        "Dot = observed rate     |     Bar end = upper bound     |     Dashed line = limit     |     Orange = upper bound exceeds limit",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.032,
        0.04,
        "Separate 95% simultaneous bounds for the primary seed and for the two active policies. The primary policy retained the reference.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(OUT / "risk.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot()
