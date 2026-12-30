"""Display risk and yield together from aggregate patient results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[3] / "reports" / "risk_adaptation"
ROWS = [
    ("source_all", "Source · 200 calibration"),
    ("source", "Source · 100 calibration"),
    ("anchored", "Anchored"),
    ("joint", "Joint"),
    ("projected", "Severe margin"),
    ("agreement", "Agreement"),
    ("confidence", "95% confidence"),
    ("severity", "Severe conformal"),
]


def plot():
    sites = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.975, top=0.72, bottom=0.19, wspace=0.11)
    ink = "#1B3147"
    fig.text(
        0.028,
        0.92,
        "Which patients receive a grade-zero call?",
        color=ink,
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.028,
        0.858,
        "DINOv3   /   200 target labels per fit   /   Adapted heads use 100 for fitting and 100 for calibration",
        fontsize=12,
        color=ink,
    )
    for j, (key, title, limit) in enumerate(
        [
            ("zero_recall", "Recall among grade 0", None),
            ("false_zero", "False zero among grades 1–4", 0.1),
            ("severe_to_zero", "False zero among grades 3–4", 0.05),
        ]
    ):
        ax = axes[j]
        ax.set_title(title, color=ink, fontsize=12, weight="bold", pad=12)
        ax.set_yticks(range(len(ROWS)), labels=[row[1] for row in ROWS])
        ax.set_ylim(len(ROWS) - 0.45, -0.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_facecolor("#F3F6F9")
        ax.axhspan(3.5, 4.5, color="#D8EAF5")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="#DCE5EB")
        if limit:
            ax.axvline(limit, linestyle="--", lw=1.5, color="#566D80")
        maximum = 0
        for idx, (site, color, marker) in enumerate(
            [
                ("EyePACS", "#0268A8", "o"),
                ("Tianjin", "#BE5009", "s"),
                ("ODIR", "#027865", "^"),
            ]
        ):
            methods = sites[site.lower()]["encoders"]["dinov3"]["200_100"]["methods"]
            values = [methods[k][key] for k, _ in ROWS]
            maximum = max(maximum, max(values))
            ax.scatter(
                values,
                [i + (idx - 1) * 0.225 for i in range(len(ROWS))],
                s=48,
                color=color,
                marker=marker,
                label=site,
                zorder=4,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_xlim(-0.035 * maximum, 1.09 * max(maximum, limit or 0))
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.02, 0.807),
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=ink,
    )
    fig.text(
        0.028,
        0.081,
        "Dashed lines mark research targets. Each panel has its own scale. ODIR uses proxy labels. Tianjin includes seven severe patients.",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.028,
        0.036,
        "A disabled rule makes no calls. Severe conformal needs at least 19 severe patients in the calibration subset.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(OUT / "tradeoffs.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    plot()
