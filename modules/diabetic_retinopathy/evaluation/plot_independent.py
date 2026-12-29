"""Forest plots for the held-out cohort and the development comparisons."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports"
INK = "#19344a"
GREEN = "#006a62"


def draw():
    def read(name):
        return json.loads((ROOT / name).read_text(encoding="utf-8"))

    fresh = read("independent/comparison.json")["paired"]
    old = read("defer/comparison.json")["gain_5_minus_soft"]
    secondary = read("defer/capacity.json")["sites"]
    labels = [
        "DeepDRiD   /   100 patients",
        "Sensitivity   /   63 patients",
        "Messidor-2   /   216 images",
        "DDR   /   215 images",
        "APTOS   /   280 images",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    fig.subplots_adjust(top=0.705, bottom=0.245, left=0.21, right=0.98, wspace=0.12)
    fig.text(
        0.035,
        0.915,
        "Does severity-aware referral transfer to a new cohort?",
        color=INK,
        size=20,
        weight="bold",
    )
    fig.text(
        0.035,
        0.85,
        "Change in weighted cost per image at 20% referral   /   Negative values favor the first policy",
        color=INK,
        size=12,
    )
    for col, (ax, title, key) in enumerate(
        zip(
            axes,
            ("Learned vs low confidence", "Direct severity vs learned"),
            ("gain_5_minus_soft", "direct_cost_minus_gain_5"),
            strict=True,
        )
    ):
        entries = [fresh[k][key] for k in ("primary", "sensitivity")]
        entries.extend(
            secondary[k]["direct_minus_gain_at_20"] if col else old[k]
            for k in ("messidor2", "ddr", "aptos")
        )
        ax.set_title(title, loc="left", size=13, color=INK, weight="bold", pad=12)
        ax.set_yticks(range(4, -1, -1), labels if not col else [""] * 5)
        ax.set_ylim(-0.55, 4.7)
        ax.set_xlim(-0.32, 0.12)
        ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])
        ax.axhspan(2.55, 4.7, color="#e5f4f1", zorder=-2)
        ax.axvline(0, color=INK, lw=1.1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10.5, colors=INK)
        ax.grid(axis="x", color="#dbe5eb", lw=0.8)
        for i, row in enumerate(entries):
            val = row["delta"]
            c = GREEN if i < 2 else "#507399"
            ax.plot(row["ci95"], [4 - i] * 2, color=c, lw=2.5, marker="|", ms=9)
            ax.scatter(val, 4 - i, color=c, s=90, zorder=4, edgecolors="white")
            ax.text(
                0.11,
                4 - i,
                f"{val:+.4f}",
                ha="right",
                va="center",
                color=c,
                weight="bold",
                size=10,
            )
    fig.text(
        0.035,
        0.104,
        "Points average five seeds. Lines are paired 95% bootstrap intervals. Shaded rows resample patients. Earlier cohorts resample images.",
        color=INK,
        fontsize=10.5,
    )
    fig.text(
        0.035,
        0.05,
        "The top left result is primary. The sensitivity subset excludes patients with perceptually similar views and overlaps the primary cohort.",
        color=INK,
        fontsize=10.5,
    )
    fig.savefig(ROOT / "independent/comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
