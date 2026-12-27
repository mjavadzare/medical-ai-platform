"""Render validation recall by grade and source field width from aggregate data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import INK, MUTED, TEAL

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/groupdro"
ROWS = {
    "baseline": "Baseline",
    "background": "Background",
    "consistent": "Mixed + consistency",
    "dro_plain_fixed": "Original   /   fixed",
    "dro_plain_05": "Original   /   η 0.05",
    "dro_plain_20": "Original   /   η 0.20",
    "dro_paired_fixed": "Mixed + consistency   /   fixed",
    "dro_paired_05": "Mixed + consistency   /   η 0.05",
    "dro_paired_20": "Mixed + consistency   /   η 0.20",
}


def draw(data, output):
    fig = plt.figure(figsize=(14.2, 6.25))
    ax = fig.add_axes([0.023, 0.035, 0.955, 0.935])
    ax.set_xlim(-4.3, 12.6)
    ax.set_ylim(10.6, -4.1)
    ax.axis("off")
    ax.text(
        -4.1,
        -3.4,
        "Which grade and field-width groups are hardest to classify?",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    ax.text(
        -4.08,
        -2.55,
        "Grouped v2 validation   •   Exact-grade recall (%) averaged over five seeds   •   Width in pixels   •   Group sizes in parentheses",
        fontsize=11,
        color=MUTED,
    )
    cmap = LinearSegmentedColormap.from_list(
        "recall", ["#f4ba86", "#fff5dc", "#cde9e1", "#006458"]
    )
    for grade in range(5):
        ax.text(
            grade * 2 + 1,
            -1.55,
            f"Grade {grade}",
            ha="center",
            color=INK,
            weight="bold",
            fontsize=11,
        )
    for i, n in enumerate(data["counts"]):
        label = "<190" if i % 2 == 0 else "≥190"
        ax.text(
            i + 0.5,
            -0.55,
            f"{label}\n({n})",
            ha="center",
            va="center",
            fontsize=9,
            color=MUTED,
        )
    for x, label in ((10.78, "Worst\nrecall (%)"), (12.0, "Drift\n(pp)")):
        ax.text(
            x,
            -0.65,
            label,
            ha="center",
            va="center",
            weight="bold",
            color=INK,
            fontsize=10,
        )
    for j, (key, label) in enumerate(ROWS.items()):
        row = data["methods"][key]
        y = j + 0.2 * (j // 3)
        ax.text(
            -0.18, y + 0.5, label, va="center", ha="right", color=INK, fontsize=10.3
        )
        for i, r in enumerate(row["cell_recall"]):
            x = i + (0.025 if not i % 2 else 0)
            color = cmap(max(0.0, min(1.0, (r - 0.20) / 0.80)))
            ax.add_patch(Rectangle((x, y), 0.975, 0.95, color=color, lw=0))
            ax.text(
                i + 0.5,
                y + 0.49,
                f"{100 * r:.1f}",
                ha="center",
                va="center",
                color="white" if r > 0.90 else INK,
                fontsize=10,
            )
        for x, metric in ((10.78, "worst_recall"), (12.0, "primary")):
            ax.text(
                x,
                y + 0.49,
                f"{100 * row['mean'][metric]:.2f}",
                va="center",
                ha="center",
                weight="bold",
                color=TEAL if metric == "worst_recall" else MUTED,
                fontsize=10.5,
            )
    ax.text(
        -4.08,
        10.28,
        "Worst recall averages the minimum from each seed. Drift measures sensitivity to changes in the exterior and scale. Lower drift indicates greater stability.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
