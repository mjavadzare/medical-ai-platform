"""Plot the quality and referral findings from aggregate results only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

OUT = Path(__file__).resolve().parents[3] / "reports/distillation"


def draw(data, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6))
    fig.subplots_adjust(left=0.065, right=0.98, wspace=0.28, top=0.69, bottom=0.27)
    fig.text(
        0.035,
        0.91,
        "What did the smaller model preserve?",
        color=INK,
        weight="bold",
        fontsize=22,
    )
    fig.text(
        0.035,
        0.824,
        "DINOv3 teacher and ConvNeXt V2 Atto students    /    Five matched training seeds    /    APTOS thresholds",
        color=MUTED,
        fontsize=12,
    )
    teacher = data["teacher"]
    student = data["runs"]["10"]["hard"]["detection"]
    sites = ["messidor2", "ddr"]

    def values(arm, k):
        rows = teacher["grading"] if arm == "teacher" else data["means"][arm]
        return [rows[t][k] for t in sites]

    for i, ax in enumerate(axes):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelcolor=MUTED)
        ax.grid(axis="y", color="#e1e7ea")
        ax.set_axisbelow(True)
        ax.set_title(
            [
                "10-NN detection AUROC",
                "Teacher referral agreement",
                "Area under risk–coverage curve",
            ][i],
            weight="bold",
            color=INK,
            fontsize=12,
            pad=16,
        )
        if not i:
            keys = ["xray", "blur", "ungradable"]
            series = [
                [d[s]["knn"]["auroc"] for s in keys]
                for d in [teacher["detection"], student]
            ]
            labels = ["X-ray", "Blur", "DDR quality"]
            legend = ["Teacher", "Student"]
            colors = [INK, TEAL]
        else:
            metric = "agreement" if i == 1 else "aurc"
            arms = ["soft", "uncertainty"]
            series = [values(a, metric) for a in arms]
            labels = ["Messidor-2", "DDR"]
            legend = ["Soft KD", "Uncertainty KD"]
            colors = [TEAL, ORANGE]
        ax.set_ylim(0, 1.15 if i == 0 else 0.95 if i == 1 else 0.72)
        x = np.arange(len(labels))
        ax.set_xticks(x, labels)
        for j, ys in enumerate(series):
            bars = ax.bar(
                x + (j - 0.5) * 0.38, ys, 0.35, color=colors[j], label=legend[j]
            )
            ax.bar_label(
                bars, fmt="%.3f", color=colors[j], padding=4, fontsize=9, weight="bold"
            )
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            frameon=False,
            ncol=2,
            fontsize=9,
        )
    fig.text(
        0.035,
        0.082,
        "Higher is better for detection and agreement. Lower is better for the risk–coverage area. The student feature bank is frozen.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.033,
        "At the APTOS cutoff, 10-NN flagged 38.6% of gradable DDR images with the teacher and 40.0% with the student.",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(path, dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((OUT / "comparison.json").read_text(encoding="utf-8")),
        OUT / "comparison.png",
    )
