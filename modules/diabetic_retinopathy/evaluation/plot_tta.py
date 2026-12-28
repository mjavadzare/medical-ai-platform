"""Plot mean F1 and the DDR order check using only the aggregate report."""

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

OUT = Path(__file__).resolve().parents[3] / "reports/test_time_adaptation"
ROWS = {
    "dro_plain_05": "ResNet50 · width GroupDRO",
    "resnet50_multi_pool": "ResNet50 · pooled",
    "resnet50_multi_dro": "ResNet50 · source GroupDRO",
    "dinov3_cls_views_dro_plain_05": "DINOv3 · views + width GroupDRO",
    "dinov3_cls_multi_pool": "DINOv3 · pooled",
    "dinov3_cls_multi_dro": "DINOv3 · source GroupDRO",
}
COLS = {
    "static": "Static",
    "mean": "Mean",
    "diagonal": "Diagonal",
    "entropy": "Entropy",
    "infomax": "InfoMax",
}


def draw(data, path):
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 6.3), gridspec_kw={"width_ratios": [5, 5, 3.8]}
    )
    fig.subplots_adjust(left=0.222, right=0.975, bottom=0.215, top=0.69, wspace=0.14)
    fig.text(
        0.028,
        0.91,
        "Online adaptation depends on the model and the stream",
        color=INK,
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.028,
        0.835,
        "Five-grade macro F1   /   Five training seeds and five shuffled orders   /   Each batch is scored before updating",
        color=MUTED,
        fontsize=12,
    )
    fig.text(
        0.028, 0.758, "■  Higher than static", color=TEAL, weight="bold", fontsize=11
    )
    fig.text(
        0.174, 0.758, "■  Lower than static", color=ORANGE, weight="bold", fontsize=11
    )
    fig.text(0.696, 0.758, "●  Shuffled mean and range", color=TEAL, fontsize=10)
    fig.text(0.875, 0.758, "◆  File order", color=ORANGE, fontsize=10)
    for j, (ax, title) in enumerate(
        zip(
            axes,
            (
                "Messidor-2  ·  350 images",
                "Balanced DDR  ·  250 images",
                "DDR order check  ·  Mean",
            ),
            strict=True,
        )
    ):
        ax.set_title(title, fontsize=13, weight="bold", pad=12, color=INK)
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks(range(len(ROWS)), list(ROWS.values()) if j == 0 else [])
        ax.tick_params(length=0, pad=7, labelcolor=INK)
        ax.spines[:].set_visible(False)
        if j < 2:
            ax.set_xticks(range(len(COLS)), list(COLS.values()))
            ax.set_xlim(-0.5, len(COLS) - 0.5)
        else:
            ax.set_xlim(0.215, 0.455)
            ax.set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
            ax.grid(axis="x", color="#d9e0e5", lw=0.7)
            ax.set_axisbelow(True)
        for i, key in enumerate(ROWS):
            row = data["targets"]["messidor2" if j == 0 else "ddr"]["methods"][key]
            if j == 2:
                v = row["mean"]
                scores = v["order_f1"]
                ax.plot([min(scores), max(scores)], [i, i], color=TEAL, lw=2.6)
                ax.scatter(np.mean(scores), i, color=TEAL, zorder=3, s=45)
                ax.scatter(
                    v["stored_order_f1"], i, color=ORANGE, marker="D", s=36, zorder=4
                )
            else:
                base = row["static"]["mean"]["macro_f1"]
                for k, name in enumerate(COLS):
                    value = row[name]["mean"]["macro_f1"]
                    color = TEAL if value >= base else ORANGE
                    alpha = 0.045 + 0.30 * min(abs(value - base) / 0.12, 1)
                    ax.add_patch(
                        plt.Rectangle(
                            (k - 0.49, i - 0.48),
                            0.98,
                            0.96,
                            facecolor=color if k else MUTED,
                            alpha=alpha if k else 0.1,
                        )
                    )
                    ax.text(
                        k,
                        i,
                        f"{value:.4f}",
                        ha="center",
                        va="center",
                        weight="bold" if k == 0 else "normal",
                        color=INK,
                        fontsize=10,
                    )
        ax.axhline(2.5, color="#a7b8c3", lw=1)
    fig.text(
        0.028,
        0.062,
        "Mean aligns running feature means. Diagonal also adjusts feature spread. The right panel compares mean alignment under shuffled and grade-blocked orders.",
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((OUT / "comparison.json").read_text(encoding="utf-8")),
        OUT / "comparison.png",
    )
