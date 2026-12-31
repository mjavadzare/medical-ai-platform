"""Draw paired AUROC contrasts and the reach of the primary queue."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parents[3] / "reports" / "lesion_specialist"
INK = "#17384b"
TEAL = "#007f73"
BLUE = "#5382aa"
GREY = "#dbe5ed"
CONTRASTS = {
    "resolution": "512 vs 224",
    "attention": "Attention vs mean",
    "weighting": "Extra weight vs standard",
}


def plot():
    report = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))
    screens = [("eyepacs", "EyePACS"), ("tianjin", "Tianjin"), ("odir", "ODIR*")]
    fig, axes = plt.subplots(
        3, 2, figsize=(13, 7.7), sharex="col", gridspec_kw={"width_ratios": [1.1, 1]}
    )
    fig.subplots_adjust(
        left=0.255, right=0.944, top=0.75, bottom=0.23, wspace=0.29, hspace=0.32
    )
    fig.text(
        0.04,
        0.91,
        "Does a local specialist find more severe cases?",
        size=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.85,
        "Five matched seeds   /   Fixed 20% referral capacity   /   Development cohorts",
        size=12,
        color=INK,
    )
    axes[0, 0].set_title(
        "Change in severe AUROC", pad=13, size=13, weight="bold", color=INK
    )
    axes[0, 1].set_title(
        "Shared misses per run", pad=13, size=13, weight="bold", color=INK
    )
    for i, (key, label) in enumerate(screens):
        site = report["sites"][key]
        ax, reach = axes[i]
        ax.axvline(0, linewidth=1, color="#829cac")
        ax.text(
            -0.68,
            0.58,
            label,
            transform=ax.transAxes,
            size=12,
            color=INK,
            weight="bold",
        )
        ax.text(
            -0.68,
            0.35,
            f"{sum(site['counts'][3:])} severe",
            transform=ax.transAxes,
            size=10,
            color=INK,
        )
        ax.set_yticks(range(3), list(CONTRASTS.values()))
        ax.set_ylim(2.5, -0.5)
        for j, name in enumerate(CONTRASTS):
            d = site["auroc_contrasts"][name]
            lo, hi = d["ci95"]
            ax.hlines(j, lo, hi, lw=2.2, color=BLUE)
            ax.scatter(d["delta"], j, s=61, c=INK, edgecolor="white", zorder=3)
        diag = site["diagnostics"]["complementary"]
        saved = site["methods"]["complementary"]["shared_saved"]
        for j, (n, c) in enumerate(
            zip(
                [diag["shared"], diag["reached"], saved],
                [GREY, BLUE, TEAL],
                strict=True,
            )
        ):
            reach.barh(j, n, height=0.68, color=c)
            reach.annotate(
                f"{n:.1f}",
                (n, j),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                size=10,
                color=INK,
            )
        reach.set_yticks([])
        reach.set_ylim(2.5, -0.5)
        reach.margins(x=0.15)
        for panel in (ax, reach):
            panel.set_axisbelow(True)
            panel.tick_params(length=0, pad=6, labelcolor=INK, labelsize=10)
            panel.grid(axis="x", color="#e3e9ef")
            panel.spines[:].set_visible(False)
    fig.legend(
        handles=[
            Patch(color=c, label=k)
            for c, k in [
                (GREY, "Missed by both graders"),
                (BLUE, "Reached by the queue"),
                (TEAL, "Recovered by the specialist"),
            ]
        ],
        loc="center",
        bbox_to_anchor=(0.75, 0.14),
        ncol=3,
        frameon=False,
        fontsize=9,
        columnspacing=1.1,
        handlelength=1.2,
    )
    fig.text(
        0.04,
        0.12,
        "Dots show mean differences. Lines show paired 95% intervals.",
        size=10.5,
        color=INK,
    )
    fig.text(
        0.04,
        0.06,
        "* ODIR uses keyword labels. Shared misses are severe patients assigned grades below 3 by both Atto and DINOv3.",
        size=10.5,
        color=INK,
    )
    fig.savefig(OUT / "comparison.png", dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
