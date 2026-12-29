"""Draw the prespecified comparison and decision controls from aggregate data."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/hierarchy"
INK = "#16344b"
ROWS = {
    "original_direct": "Previous joint model",
    "mass_05_direct": "Mass loss 0.5",
    "mass_01_direct": "Mass loss 0.1",
    "mass_10_direct": "Mass loss 1.0",
    "cdf_direct": "CDF product",
    "bounds_direct": "CDF bounds",
    "original_max": "Previous + higher eye",
    "original_map": "Previous + joint MAP",
}
PANELS = (
    ("boundary_disagreement", "Disagree on severity", "#007868"),
    ("both_wrong_boundary", "Agree on wrong severity", "#a14f13"),
    ("patient_misses", "Severe patients missed", "#604b9c"),
)


def draw():
    data = json.loads((ROOT / "comparison.json").read_text(encoding="utf-8"))["means"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 7.2))
    fig.subplots_adjust(left=0.207, right=0.968, wspace=0.105, top=0.74, bottom=0.18)
    fig.text(
        0.035,
        0.91,
        "Does better agreement lead to fewer missed cases?",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.85,
        "DeepDRiD   /   100 patients, 30 with grades 3–4   /   20 patients referred to DINOv3   /   Five-seed averages",
        fontsize=12,
        color=INK,
    )
    for col, (ax, (key, title, color)) in enumerate(zip(axes, PANELS, strict=True)):
        ax.set_title(title, fontsize=12.5, weight="bold", color=INK, loc="left", pad=13)
        ax.set_xlim(-0.25, 14.9)
        ax.set_ylim(-0.6, 7.6)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_yticks(range(7, -1, -1), list(ROWS.values()) if not col else [""] * 8)
        ax.tick_params(length=0, pad=7, colors=INK, labelsize=11)
        ax.grid(axis="x", color="#dbe5ee", lw=0.7)
        ax.set_axisbelow(True)
        ax.axhspan(5.5, 7.6, zorder=-2, color="#e8f3f3")
        ax.axhline(1.5, color="#9eb1c0", ls="--", lw=1)
        ax.spines[:].set_visible(False)
        for i, name in enumerate(ROWS):
            value = data[name][key]
            ax.barh(7 - i, value, height=0.38, color=color, alpha=1 if i < 2 else 0.65)
            ax.text(
                value + 0.32,
                7 - i,
                f"{value:.1f}",
                va="center",
                color=INK,
                weight="bold" if i < 2 else "normal",
                fontsize=11,
            )
    fig.text(
        0.035,
        0.08,
        "The shaded rows show the primary comparison. The last two rows force agreement at inference using the original model.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.034,
        "Severity compares the patient grade with the higher predicted eye grade at grade 3. Columns overlap and should be read separately.",
        color=INK,
        fontsize=11,
    )
    fig.savefig(ROOT / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    draw()
