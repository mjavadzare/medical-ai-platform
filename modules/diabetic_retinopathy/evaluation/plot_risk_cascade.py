"""Plot the prespecified matched contrasts using aggregate outcomes only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports" / "risk_cascade"
PANELS = [
    ("patient_cost", "Weighted cost", "per 100 patients", (-3.1, 0.4), [-3, -2, -1, 0]),
    (
        "zero_recall",
        "Grade-zero recall",
        "percentage points",
        (-0.5, 4.5),
        [0, 1, 2, 3, 4],
    ),
    (
        "false_zero",
        "False zero, grades 1–4",
        "percentage points",
        (-0.25, 2.4),
        [0, 1, 2],
    ),
    (
        "severe_to_zero",
        "False zero, grades 3–4",
        "percentage points",
        (-0.25, 1.82),
        [0, 0.5, 1, 1.5],
    ),
]


def plot():
    sites = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    fig.subplots_adjust(left=0.089, right=0.978, top=0.67, bottom=0.245, wspace=0.14)
    ink = "#142D42"
    fig.text(
        0.03,
        0.9,
        "What changed at the same 20% referral capacity?",
        weight="bold",
        color=ink,
        fontsize=21,
    )
    fig.text(
        0.03,
        0.815,
        "Protected Atto agreement minus constrained referral    /    200 local labels    /    Paired 95% intervals",
        fontsize=12,
        color=ink,
    )
    for i, (key, title, unit, limits, ticks) in enumerate(PANELS):
        ax = axes[i]
        ax.set_title(title, pad=13, fontsize=12, weight="bold", color=ink)
        ax.set_xlabel(unit, fontsize=10, labelpad=7, color="#495E70")
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#F2F6FA")
        ax.set_xlim(limits)
        ax.set_xticks(ticks)
        ax.set_ylim(-0.53, 2.8)
        ax.tick_params(length=0, pad=6, labelcolor=ink)
        ax.axvline(0, color="#6A8091", lw=1.1, linestyle="--")
        if key == "false_zero":
            ax.axvline(2, color="#AC4C23", lw=1.1, linestyle=":")
        names = ["EyePACS", "Tianjin", "ODIR"]
        ax.set_yticks([2, 1, 0], labels=names if i == 0 else [""] * 3)
        for j, name in enumerate(names):
            p = sites[name.lower()]["paired"][key]
            delta = 100 * p["delta"]
            lo, hi = [v * 100 for v in p["ci95"]]
            color = "#036D76" if i < 2 else "#BC4C1E"
            ax.plot([lo, hi], [2 - j] * 2, color=color, lw=2.7, solid_capstyle="round")
            ax.scatter(delta, 2 - j, color=color, edgecolor="white", s=62, zorder=4)
            ax.text(
                delta,
                2.22 - j,
                f"{delta:+.2f}" if delta else "0.00",
                color=color,
                weight="bold",
                ha="center",
                fontsize=10,
            )
    fig.text(
        0.03,
        0.049,
        "The dotted line marks the +2 point allowance. Severe misses stayed constant. Tianjin has seven severe cases. ODIR uses proxy grades.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(ROOT / "paired.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    plot()
