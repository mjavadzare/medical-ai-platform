"""Plot absolute EyePACS metrics for the locked patient-only comparison."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[3] / "reports/robust_grading"
ARMS = {
    "original": "Original training",
    "resolution": "Resolution",
    "geometry": "Frame geometry",
    "interpolation": "Interpolation",
    "mixture": "Mixture",
    "consistent": "Mixture + consistency",
}
INK = "#16344b"
TEAL = "#007668"
RUST = "#ac411c"


def draw():
    sites = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))["sites"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 7))
    fig.subplots_adjust(left=0.21, right=0.97, top=0.71, bottom=0.23, wspace=0.15)
    fig.text(
        0.036,
        0.907,
        "Does robust training improve grading on EyePACS?",
        fontsize=21,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.036,
        0.837,
        "Patient-only referral    /    2,288 patients    /    458 referrals to DINOv3    /    Five matched seeds",
        color=INK,
        fontsize=12,
    )
    metrics = (
        ("zero_recall", "Grade-zero recall ↑"),
        ("patient_misses", "Severe miss rate ↓"),
        ("patient_overcalls", "Overcall rate ↓"),
        ("patient_cost", "Cost per patient ↓"),
    )
    for i, (ax, (metric, title)) in enumerate(zip(axes, metrics, strict=True)):

        def values(site, metric=metric):
            grades = sites[site]["sample"]["patient_grades"]
            denom = {
                "patient_misses": sum(grades[3:]),
                "patient_overcalls": sum(grades[:3]),
            }.get(metric, 1)
            return [
                sites[site]["outcomes"][arm]["means"]["patient"][metric] / denom
                for arm in ARMS
            ]

        primary, strict = values("eyepacs"), values("eyepacs_strict")
        high = max(*primary, *strict)
        ax.set(xlim=(0, high * 1.4), ylim=(-0.55, 5.55), yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dae3e9")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if i < 3:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=14)
        ax.axvline(primary[0], color="#7693a8", lw=1.3, ls="--")
        for j, (label, p, s) in enumerate(
            zip(ARMS.values(), primary, strict, strict=True)
        ):
            y = 5 - j
            if i == 0:
                ax.text(
                    -0.94,
                    y,
                    label,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=INK,
                    fontsize=11.7,
                    weight="bold" if j in (0, 5) else "normal",
                )
            ax.barh(y, p, height=0.46, color=INK if j == 0 else TEAL)
            ax.scatter(s, y, s=51, color=RUST, edgecolor="white", linewidth=1, zorder=4)
            ax.text(
                max(p, s) + high * 0.055,
                y,
                format(p, ".1%" if i < 3 else ".4f"),
                va="center",
                color=INK,
                fontsize=10.8,
                weight="bold",
            )
    fig.text(
        0.036,
        0.107,
        "Bars and values show the main sample. Orange dots show the stricter overlap screen (1,216 patients).",
        color=INK,
        fontsize=11.5,
    )
    fig.text(
        0.036,
        0.053,
        "Dashed lines mark original training. Denominators are 1,615 grade-zero patients, 121 severe patients and 2,167 nonsevere patients.",
        color=INK,
        fontsize=10.6,
    )
    fig.savefig(ROOT / "comparison.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw()
