"""Render aggregate grading performance and severe undercalls on the same patients."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/multiview"
INK = "#18344b"
TEAL = "#006960"
BLUE = "#465da2"
ROWS = {
    "field1": "Field 1 only",
    "field2": "Field 2 only",
    "late": "Mean probabilities",
    "mean": "Mean embeddings",
    "attention": "Attention",
    "joint_max": "Joint, higher eye grade",
    "joint": "Joint, patient head",
}


def draw():
    means = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))["means"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.9))
    fig.subplots_adjust(left=0.21, right=0.966, top=0.715, bottom=0.185, wspace=0.14)
    fig.text(
        0.035,
        0.914,
        "Does combining four views improve patient grading?",
        size=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.855,
        "100 patients   /   Five matched seeds   /   Lower values are better in both panels",
        color=INK,
        size=12,
    )
    for col, (ax, metric, title) in enumerate(
        zip(
            axes,
            ("patient_mae", "patient_misses"),
            ("Mean absolute grade error", "Severe undercalls among 30 patients"),
            strict=True,
        )
    ):
        ax.set_ylim(-0.65, 6.65)
        ax.set_yticks(range(6, -1, -1), list(ROWS.values()) if not col else [""] * 7)
        ax.set_title(title, color=INK, fontsize=13, weight="bold", loc="left", pad=12)
        ax.set_xlim(*((0.33, 0.65) if not col else (5, 12)))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10.5, colors=INK)
        ax.grid(axis="x", color="#dce4ee", lw=0.7)
        for i, arm in enumerate(ROWS):
            y = 6 - i
            if arm in ("joint", "late"):
                ax.axhspan(y - 0.49, y + 0.49, color="#eaf5f3", zorder=-2)
            for encoder, label, color, offset, shape in (
                ("convnextv2", "ConvNeXt Atto", TEAL, 0.175, "o"),
                ("dinov3", "DINOv3", BLUE, -0.175, "D"),
            ):
                value = means[encoder + "_" + arm][metric]
                ax.scatter(
                    value,
                    y + offset,
                    c=color,
                    marker=shape,
                    s=55,
                    label=label if i == 0 else None,
                )
                ax.annotate(
                    f"{value:.1f}" if col else f"{value:.3f}",
                    (value, y + offset),
                    xytext=(9, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=9.5,
                    color=color,
                    weight="bold",
                )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.022, 0.842),
        frameon=False,
        fontsize=11,
        labelcolor=INK,
    )
    fig.text(
        0.035,
        0.075,
        "Shaded rows mark the primary Atto comparison. Its paired MAE change was −0.064 grades (95% patient interval −0.176 to +0.052).",
        color=INK,
        size=10.5,
    )
    fig.text(
        0.035,
        0.028,
        "A severe undercall means the patient’s true grade was 3 or 4 and the prediction was below 3. These runs use no referral.",
        color=INK,
        size=10.5,
    )
    fig.savefig(ROOT / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
