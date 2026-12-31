"""Draw changes from the constrained queue using the committed aggregates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[3] / "reports" / "explicit_lesions"
INK = "#18344a"
ARMS = {
    "complementary": "Weak specialist",
    "dino_probe": "DINOv3 probe",
    "fusion": "Fusion",
    "adjusted": "Adjusted fusion",
}


def plot():
    sites = json.loads((OUT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 7), sharex="col")
    fig.subplots_adjust(left=0.27, right=0.96, top=0.77, bottom=0.18, hspace=0.26)
    fig.text(
        0.04,
        0.92,
        "Can lesion masks help recover severe cases?",
        color=INK,
        weight="bold",
        size=19,
    )
    fig.text(
        0.04,
        0.857,
        "Change from constrained referral in percentage points   /   20% queue   /   Lower is better",
        color=INK,
        size=12,
    )
    for i, (k, title) in enumerate(
        [("eyepacs", "EyePACS"), ("tianjin", "Tianjin"), ("odir", "ODIR*")]
    ):
        for j, (metric, label) in enumerate(
            [
                ("severe_miss_rate", "Missed among severe patients"),
                ("overcall_rate", "Flagged among non-severe patients"),
            ]
        ):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, weight="bold", color=INK, pad=12)
            if j == 0:
                ax.text(
                    -0.73,
                    0.45,
                    title,
                    transform=ax.transAxes,
                    color=INK,
                    weight="bold",
                    size=12,
                )
            ax.axvline(0, color="#7893a5", lw=1)
            if j:
                ax.axvline(2, color="#c35b36", ls="--", lw=1.5)
            for row, (name, color) in enumerate(
                zip(ARMS, ["#899aaa", "#5975af", "#008778", "#813c87"], strict=True)
            ):
                d = sites[k]["paired_vs_constrained"][name][metric]
                lo, hi = d["ci95"]
                ax.hlines(row, 100 * lo, 100 * hi, lw=2, color=color)
                ax.scatter(
                    100 * d["delta"],
                    row,
                    s=50,
                    color=color,
                    edgecolor="white",
                    zorder=3,
                )
            ax.set_yticks(range(4), list(ARMS.values()) if not j else [])
            ax.set_ylim(3.5, -0.5)
            ax.grid(axis="x", color="#e4eaed")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, labelcolor=INK)
    fig.text(
        0.04,
        0.078,
        "Dots show five-seed means with paired 95% intervals. The dashed line marks the two-point overcall allowance.",
        color=INK,
    )
    fig.text(
        0.04,
        0.035,
        "* ODIR uses keyword labels. Tianjin has only seven severe patients. These screens informed earlier development.",
        color=INK,
    )
    fig.savefig(OUT / "comparison.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    plot()
