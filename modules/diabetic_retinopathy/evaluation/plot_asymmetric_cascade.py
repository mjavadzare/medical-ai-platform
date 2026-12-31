"""Plot the aggregate benefits and remaining grade-zero failures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3] / "reports" / "asymmetric_cascade"
PANELS = [
    ("asymmetric", "Cost reduction", "loss units per 100 patients", -100),
    ("zero_recall", "Grade-zero recall gain", "percentage points", 100),
    (
        "severe_to_zero",
        "Extra severe cases graded zero",
        "decisions across 50 runs",
        None,
    ),
]


def plot():
    sites = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))["sites"]
    ink = "#192E43"
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.66, bottom=0.23, wspace=0.19)
    fig.text(
        0.025,
        0.91,
        "Lower average cost still leaves severe errors",
        color=ink,
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.025,
        0.835,
        "Change from constrained referral   /   200 local labels   /   Identical 20% specialist queue",
        fontsize=12,
        color=ink,
    )
    names = ["EyePACS", "Tianjin", "ODIR"]
    for i, (key, title, unit, factor) in enumerate(PANELS):
        ax = axes[i]
        ax.set_title(title, color=ink, weight="bold", pad=10, fontsize=12)
        ax.set_xlabel(unit, color=ink, labelpad=6)
        ax.set_yticks([2, 1, 0], labels=names if i == 0 else [""] * 3)
        ax.set_ylim(-0.49, 2.49)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#F4F7FA")
        ax.grid(axis="x", color="#DFE6EB", zorder=0)
        for offset, method, label, color in [
            (0.17, "agreement", "Previous agreement", "#64758C"),
            (-0.17, "selected", "Asymmetric policy", "#067667"),
        ]:
            for j, site in enumerate(names):
                block = sites[site.lower()]
                gain = (
                    block["budgets"]["200"]["methods"][method][key]
                    - block["reference"][key]
                )
                value = (
                    factor * gain
                    if factor
                    else round(gain * 50 * sum(block["counts"][3:]))
                )
                y = 2 - j + offset
                ax.barh(
                    y,
                    value,
                    height=0.245,
                    color=color,
                    zorder=2,
                    label=label if j == 0 else None,
                )
                ax.annotate(
                    f"{value:.2f}" if factor else str(value),
                    xy=(value, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    color=color,
                    va="center",
                    weight="bold",
                )
        ax.set_xlim(0, [2.7, 3.6, 9][i])
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.016, 0.76),
        frameon=False,
        ncol=2,
        labelcolor=ink,
    )
    fig.text(
        0.025,
        0.045,
        "The right panel counts repeated decisions on the same patients. Tianjin has seven severe patients. ODIR uses keyword-derived grades.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    plot()
