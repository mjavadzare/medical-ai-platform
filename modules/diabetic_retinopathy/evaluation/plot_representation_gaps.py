"""Plot paired differences in grade-zero AUROC using aggregate results only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3] / "reports/representation"
INK = "#193750"
STYLES = [("convnextv2", "Atto", "#00756d"), ("dinov3", "DINOv3", "#7149a4")]


def draw():
    sites = json.loads((ROOT / "probes.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.25, top=0.69, wspace=0.18)
    fig.text(
        0.04,
        0.91,
        "How much does training on local labels change ranking?",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.843,
        "Grade zero versus grades 1–4   /   Within-site minus source-trained AUROC   /   Five held-out folds",
        color=INK,
        size=11,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=color, marker="o", label=label)
            for _, label, color in STYLES
        ],
        loc="lower left",
        bbox_to_anchor=(0.032, 0.737),
        ncols=2,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    for j, (ax, title) in enumerate(
        zip(axes, ("Main sample", "Strict subset"), strict=True)
    ):
        ax.set_title(title, color=INK, weight="bold", pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelcolor=INK, labelsize=11)
        ax.set(
            xlim=(-0.36, 0.23),
            ylim=(-0.52, 2.52),
            xticks=[-0.3, -0.2, -0.1, 0, 0.1, 0.2],
        )
        ax.set_yticks([2, 1, 0], ["EyePACS", "Tianjin", "ODIR*"] if not j else [""] * 3)
        ax.grid(axis="x", color="#dce6ee")
        ax.axvline(0, color="#7990a2", lw=1.5)
        for i, name in enumerate(("eyepacs", "tianjin", "odir")):
            values = sites[name + ("_strict" if j else "")]["probes"]
            for dy, (key, _, color) in zip((0.145, -0.145), STYLES, strict=True):
                y = 2 - i + dy
                left, right = values[key]["ci95"]
                ax.hlines(y, left, right, color=color, lw=2.7)
                ax.plot(
                    values[key]["gap"], y, marker="o", color=color, mec="white", ms=9
                )
    fig.text(
        0.04,
        0.118,
        "Right of zero favors local training. Lines show paired 95% intervals conditional on the fitted probes and patient folds.",
        size=10.5,
        color=INK,
    )
    fig.text(
        0.04,
        0.063,
        "* ODIR uses keyword-derived grades. The strict Tianjin subset contains 108 patients, including 21 with nonzero grades.",
        size=10.5,
        color=INK,
    )
    fig.savefig(ROOT / "gaps.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw()
