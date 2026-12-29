"""Draw paired changes and conditional intervals from the aggregate report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/disagreement"
INK = "#16344b"


def draw():
    data = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))
    full = data["paired_full_minus_reference"]
    rows = [
        ("Full vs direct", "Primary", full["direct"], "#a64121"),
        ("Full vs eye summaries", "Feature ablation", full["eyes"], "#006f6a"),
        (
            "Patient only vs direct",
            "Post hoc",
            data["posthoc_patient_minus_direct"],
            "#52569e",
        ),
    ]
    panels = [
        ("Cost per patient", "patient_cost", 1, 3, 0.16, [-0.1, 0, 0.1]),
        (
            "Severe misses per 100 patients",
            "patient_misses",
            100,
            1,
            3.4,
            [-3, -2, -1, 0, 1, 2, 3],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.8))
    fig.subplots_adjust(left=0.265, right=0.965, top=0.715, bottom=0.235, wspace=0.16)
    fig.text(
        0.04,
        0.89,
        "Does disagreement improve referral decisions?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.04,
        0.818,
        "DeepDRiD    /    100 patients, 30 severe    /    20 referrals to DINOv3    /    Five matched seeds",
        fontsize=12,
        color=INK,
    )
    for ax, (title, metric, scale, places, limit, ticks) in zip(
        axes, panels, strict=True
    ):
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=12)
        ax.set(xlim=(-limit, limit), ylim=(-0.4, 2.6), xticks=ticks, yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.grid(axis="x", color="#e1eaef")
        ax.axvline(0, color="#658096", lw=1.3)
        for j, (label, subtitle, record, color) in enumerate(rows):
            y = 2 - j
            if ax is axes[0]:
                ax.text(
                    -0.55,
                    y + 0.1,
                    label,
                    transform=ax.get_yaxis_transform(),
                    fontsize=12,
                    weight="bold",
                    color=INK,
                )
                ax.text(
                    -0.55,
                    y - 0.18,
                    subtitle,
                    transform=ax.get_yaxis_transform(),
                    fontsize=11,
                    color=color,
                )
            change = record[metric]
            lo, hi = [v * scale for v in change["ci95"]]
            point = change["delta"] * scale
            ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round")
            ax.scatter(point, y, s=110, color=color, edgecolors="white", zorder=3)
            text = f"{point:+.{places}f}  [{lo:.{places}f}, {hi:.{places}f}]".replace(
                "-", "−"
            )
            ax.text(
                0,
                y + 0.19,
                text,
                ha="center",
                fontsize=11,
                color=color,
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
    fig.text(
        0.04,
        0.10,
        "Negative values favor the first policy in each row. Brackets show paired 95% bootstrap intervals.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.05,
        "Each of 2,000 draws resamples whole patients and reranks referrals. The validation cohort was reused.",
        color=INK,
        fontsize=10,
    )
    fig.savefig(ROOT / "comparison.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw()
