"""Render the main field contrasts and shared grade-zero errors from aggregates."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[3] / "reports/domain_failure"
INK = "#16344b"
SITES = (
    ("both", "DeepDRiD  ·  Both fields"),
    ("field1", "DeepDRiD  ·  Field 1"),
    ("field2", "DeepDRiD  ·  Field 2"),
    ("eyepacs", "EyePACS"),
    ("eyepacs_strict", "EyePACS  ·  Strict subset"),
)


def draw():
    cohorts = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))[
        "cohorts"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(left=0.253, right=0.957, top=0.705, bottom=0.242, wspace=0.16)
    fig.text(
        0.035,
        0.902,
        "Where does grade-zero recognition break down?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.833,
        "Patients with both eyes labeled grade 0    /    Five matched seeds    /    Frozen grading and referral models",
        fontsize=12,
        color=INK,
    )
    for i, ax in enumerate(axes):
        ax.set_title(
            ("Correct with patient-only referral", "Both standalone graders wrong")[i],
            fontsize=13,
            weight="bold",
            pad=13,
            color=INK,
        )
        ax.spines[:].set_visible(False)
        ax.set(xlim=(0, 115), ylim=(-0.5, 4.5), yticks=[], xticks=[0, 25, 50, 75, 100])
        ax.tick_params(length=0, colors=INK)
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="x", color="#dae4eb", zorder=0)
        ax.set_axisbelow(True)
        color = ("#00786f", "#b34523")[i]
        for j, (name, label) in enumerate(SITES):
            r = cohorts[name]
            y = 4 - j
            if i == 0:
                ax.text(
                    -0.7,
                    y,
                    label,
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11.5,
                    color=INK,
                    weight="bold",
                )
            value = 100 * (
                r["means"]["patient"]["zero_recall"]
                if i == 0
                else r["grade_zero"]["both_wrong"]
            )
            ax.barh(y, value, height=0.48, color=color)
            ax.text(
                value + 2,
                y,
                f"{value:.1f}%",
                color=INK,
                weight="bold",
                va="center",
                fontsize=11,
            )
        ax.axhline(1.5, color="#91a6b7", lw=1)
    fig.text(
        0.035,
        0.118,
        "Grade-zero patients     DeepDRiD   30     /     EyePACS   1,615     /     Strict subset   871",
        fontsize=11.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.06,
        "Both graders can miss the same patient. Switching between their two predicted grades cannot correct those errors.",
        fontsize=10.75,
        color=INK,
    )
    fig.savefig(ROOT / "comparison.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw()
