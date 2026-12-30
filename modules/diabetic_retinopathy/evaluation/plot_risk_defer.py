"""Risk and coverage for the primary student from aggregate results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[3] / "reports/risk_defer"
INK = "#18354b"
STYLES = {
    "uniform": ("Uniform expectation", "#697782", "--", "s"),
    "patient": ("Patient-only", "#b14921", "-", "o"),
    "unconstrained": ("Cost regression", "#604ca1", "--", "^"),
    "constrained": ("Risk-constrained", "#00756d", "-", "D"),
}


def draw():
    results = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    fig.subplots_adjust(
        left=0.104, right=0.96, top=0.747, bottom=0.159, wspace=0.23, hspace=0.41
    )
    fig.text(
        0.039,
        0.928,
        "Referral capacity and patient grading risk",
        weight="bold",
        size=21,
        color=INK,
    )
    fig.text(
        0.039,
        0.873,
        "Combined KD student   /   Five matched seeds   /   Shaded region marks the primary 20% referral comparison",
        size=12,
        color=INK,
    )
    for j, (key, title) in enumerate([("eyepacs", "EyePACS"), ("tianjin", "Tianjin")]):
        site = results["sites"][key]
        rates = site["outcomes"]["combined"]["rates"]
        for i, metric in enumerate(["patient_cost", "retained_error"]):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dbe5eb")
            ax.axvspan(79.1, 80.9, facecolor="#e5eef4", zorder=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=7, labelcolor=INK)
            ax.set(xlim=(58, 102), xticks=[60, 70, 80, 90, 100])
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            if i:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
                ax.set_xlabel("Patients graded by Atto", color=INK, labelpad=10)
            if not j:
                ax.set_ylabel(
                    "Cost per patient" if not i else "Error among retained patients",
                    labelpad=13,
                    color=INK,
                )
            ax.set_title(
                f"{title}    /    "
                + ("Final decisions" if not i else "Atto decisions only"),
                weight="bold",
                color=INK,
                pad=12,
            )
            for method, (label, color, line, marker) in STYLES.items():
                points = [rates[str(c)][method] for c in (40, 30, 20, 10)] + [
                    rates["0"]["atto"]
                ]
                ax.plot(
                    [100 * p["coverage"] for p in points],
                    [p[metric] for p in points],
                    color=color,
                    marker=marker,
                    ls=line,
                    label=label,
                    ms=6,
                    lw=2.4 if method == "constrained" else 1.7,
                )
            ax.margins(y=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.037, 0.843),
        ncol=4,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    fig.text(
        0.039,
        0.047,
        "Lower values are better. Axes use different scales. At 90% coverage neither student met both source constraints.",
        color=INK,
        size=11,
    )
    fig.savefig(ROOT / "coverage.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    draw()
