"""Plot transfer and achieved specificity from the aggregate reports only."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

REPORTS = Path(__file__).resolve().parents[3] / "reports"
OUTPUT = REPORTS / "external/idrid"
ROWS = {
    "consistent": "ResNet50 · mixed CE",
    "ord_paired_cost": "ResNet50 · mixed cost",
    "dinov3_cls_consistent": "DINOv3 CLS · mixed CE",
    "dinov2_patch_width": "DINOv2 patches · width",
    "dinov3_cls_ord_paired_cost": "DINOv3 CLS · mixed cost",
    "baseline": "ResNet50 · original CE",
    "background": "ResNet50 · background",
    "dro_plain_05": "ResNet50 · GroupDRO",
    "convnextv2_consistent": "ConvNeXt V2 · mixed CE",
    "dinov2_cls_consistent": "DINOv2 CLS · mixed CE",
    "dinov3_patch_consistent": "DINOv3 patches · mixed CE",
}


def draw(internal, external, path):
    if (
        internal["split_sha256"] != external["aptos_split_sha256"]
        or internal["selection"] != external["selection"]
    ):
        raise ValueError("Mismatched benchmark")
    fig, axes = plt.subplots(1, 3, figsize=(14, 7.6))
    fig.subplots_adjust(left=0.212, right=0.974, top=0.74, bottom=0.155, wspace=0.22)
    fig.text(
        0.03,
        0.925,
        "How well do the frozen models transfer to IDRiD?",
        weight="bold",
        fontsize=20,
        color=INK,
    )
    fig.text(
        0.03,
        0.865,
        "Five-seed means   /   Five prespecified models above the divider   /   Selected internal reference highlighted",
        color=MUTED,
        fontsize=11,
    )
    fig.text(
        0.03, 0.807, "●  APTOS validation (560)", color=TEAL, fontsize=11, weight="bold"
    )
    fig.text(0.245, 0.807, "●  IDRiD (507)", color=ORANGE, fontsize=11, weight="bold")
    for j, (col, title) in enumerate(
        [
            ("macro_f1", "Five-grade macro F1"),
            ("auroc", "AUROC for grades ≥2"),
            ("specificity3", "Grade ≥3 sensitivity / specificity"),
        ]
    ):
        ax = axes[j]
        ax.set_title(title, fontsize=11, color=INK, weight="bold", pad=10)
        ax.set_ylim(len(ROWS) - 0.5, -0.5)
        ax.set_yticks(
            range(len(ROWS)), list(ROWS.values()) if j == 0 else [""] * len(ROWS)
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axhline(4.5, color="#b5c4cc", lw=1)
        if j == 2:
            ax.set_xlim(0, 1)
            ax.set_xticks([])
        for i, key in enumerate(ROWS):
            selected = key == external["selection"]
            if selected or i % 2 == 0:
                ax.axhspan(
                    i - 0.5,
                    i + 0.5,
                    color="#dcefe9" if selected else "#f4f7f8",
                    zorder=-1,
                )
            row = external["methods"][key]["means"]["clean"]
            if j == 2:
                ax.text(
                    0.5,
                    i,
                    f"{row['sensitivity3']:.1%}   /   {row['specificity3']:.1%}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=INK,
                    weight="bold" if selected else "normal",
                )
            else:
                a = internal["methods"][key]["mean"][col]
                b = row[col]
                ax.plot([a, b], [i, i], color="#a1b1be", lw=2)
                ax.scatter([a, b], [i, i], color=[TEAL, ORANGE], s=42, zorder=3)
    fig.text(
        0.03,
        0.044,
        "Right column shows IDRiD only. Cutoffs were fixed on APTOS validation at ≥95% specificity for each seed. No external fitting.",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def export_summary(internal, external, path):
    rows = []
    for name, entry in external["methods"].items():
        source = internal["methods"][name]["mean"]
        target = entry["means"]["clean"]
        rows.append(
            {
                "method": name,
                "internal_reference": name == external["selection"],
                "prespecified_comparator": name in external["paired_delta_95"],
                "aptos_macro_f1": source["macro_f1"],
                "idrid_minus_aptos_macro_f1": target["macro_f1"] - source["macro_f1"],
                "aptos_auroc": source["auroc"],
                **{f"idrid_{k}": v for k, v in target.items()},
                **{
                    f"idrid_{s}_macro_f1": m["macro_f1"]
                    for s, m in entry["means"].items()
                    if s != "clean"
                },
            }
        )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    source = json.loads(
        (REPORTS / "shortcut_mitigation/foundation/comparison.json").read_text(
            encoding="utf-8"
        )
    )
    target = json.loads((OUTPUT / "comparison.json").read_text(encoding="utf-8"))
    draw(source, target, OUTPUT / "comparison.png")
    export_summary(source, target, OUTPUT / "summary.csv")
