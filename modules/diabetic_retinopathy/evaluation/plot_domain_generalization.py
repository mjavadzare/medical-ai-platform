"""Build the all-method CSV and matched comparison from aggregate reports."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)
from modules.diabetic_retinopathy.training import train_domain_generalization as dg
from modules.diabetic_retinopathy.training.domain_generalization import TRANSFORMS

REPORTS = dg.OUTPUT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary(source, target):
    prior = read(REPORTS / "shortcut_mitigation/foundation/comparison.json")
    old = read(REPORTS / "external/idrid/comparison.json")
    if (
        source["split_sha256"] != target["aptos_split_sha256"]
        or source["split_sha256"] != prior["split_sha256"]
        or source["split_sha256"] != old["aptos_split_sha256"]
        or target["cohort"] != old["cohort"]
        or target["geometric_review"] != old["geometric_review"]
    ):
        raise ValueError("Incompatible benchmark reports")
    internal = {k: v["mean"] for k, v in prior["methods"].items()}
    external = {k: v["means"]["clean"] for k, v in old["methods"].items()}
    others = {
        k: {
            subset: entry["macro_f1"]
            for subset, entry in v["means"].items()
            if subset != "clean"
        }
        for k, v in old["methods"].items()
    }
    for name, row in source["methods"].items():
        if name in dg.CONTROLS:
            continue
        if name in internal:
            raise ValueError("Conflicting method name")
        internal[name] = row["mean"]
        external[name] = target["methods"][name]["mean"]
        others[name] = target["methods"][name]["sensitivity_f1"]
    aliases = {old: new for new, old in dg.CONTROLS.items()}
    for name, a in internal.items():
        b = external[name]
        yield {
            "method": name,
            "dg_arm": aliases.get(name, name if name in source["methods"] else ""),
            "aptos_macro_f1": a["macro_f1"],
            "aptos_auroc": a["auroc"],
            "aptos_worst_recall": a["worst_recall"],
            "aptos_drift": a["primary"],
            **{f"idrid_{k}": v for k, v in b.items()},
            **{f"idrid_{k}_macro_f1": v for k, v in others[name].items()},
        }


def draw(rows, path):
    values = {r["dg_arm"]: r for r in rows if r["dg_arm"]}
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.5))
    fig.subplots_adjust(left=0.158, right=0.975, bottom=0.18, top=0.70, wspace=0.13)
    fig.text(
        0.032,
        0.91,
        "Does removing framing cues improve transfer?",
        weight="bold",
        color=INK,
        fontsize=21,
    )
    fig.text(
        0.032,
        0.848,
        "Five-seed means     /     Changes relative to the unmodified features in each row",
        fontsize=12,
        color=MUTED,
    )
    fig.text(0.032, 0.79, "■   Improvement", color=TEAL, fontsize=11, weight="bold")
    fig.text(0.185, 0.79, "■   Decline", color=ORANGE, fontsize=11, weight="bold")
    fig.text(
        0.307,
        0.79,
        "Darker shading indicates a larger change within that panel.",
        color=MUTED,
        fontsize=11,
    )
    panels = [
        ("aptos_macro_f1", "APTOS macro F1 ↑", 1),
        ("aptos_drift", "APTOS drift (pp) ↓", -100),
        ("idrid_macro_f1", "IDRiD macro F1 ↑", 1),
    ]
    for j, (metric, title, scale) in enumerate(panels):
        ax = axes[j]
        mat = np.array(
            [
                [values[f"{encoder}_{t}_{recipe}"][metric] for t in TRANSFORMS]
                for encoder in dg.ENCODERS
                for recipe in dg.RECIPES
            ]
        )
        changes = (mat - mat[:, :1]) * scale
        limit = max(np.abs(changes).max(), 1e-8)
        ax.set_title(title, weight="bold", pad=13, color=INK, fontsize=13)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(3.5, -0.5)
        ax.set_xticks(range(5), ["None", "Width", "Views", "Joint", "Random"])
        ax.set_yticks(
            range(4),
            [
                "ResNet50  ·  CE",
                "ResNet50  ·  GroupDRO",
                "DINOv3 CLS  ·  CE",
                "DINOv3 CLS  ·  GroupDRO",
            ]
            if not j
            else [],
        )
        ax.tick_params(length=0, pad=8, labelcolor=INK)
        ax.spines[:].set_visible(False)
        for (i, k), v in np.ndenumerate(mat):
            delta = changes[i, k]
            color = TEAL if delta > 0 else ORANGE
            ax.add_patch(
                plt.Rectangle(
                    (k - 0.485, i - 0.48),
                    0.97,
                    0.96,
                    facecolor=color if k else MUTED,
                    alpha=0.04 + 0.27 * abs(delta) / limit if k else 0.10,
                )
            )
            label = f"{v:.3f}" if scale == 1 else f"{v * 100:.2f}"
            ax.text(
                k,
                i,
                label,
                ha="center",
                va="center",
                color=INK,
                weight="bold" if k == 0 else "normal",
                fontsize=11,
            )
        ax.axhline(1.5, color="white", lw=4)
    fig.text(
        0.032,
        0.047,
        "None = original features.   Views = background and scale.   Drift = absolute change in P(grade ≥2).   IDRiD results are exploratory.",
        color=MUTED,
        fontsize=11,
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    rows = list(
        summary(read(dg.OUTPUT / "source.json"), read(dg.OUTPUT / "comparison.json"))
    )
    with (dg.OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows, dg.OUTPUT / "comparison.png")


if __name__ == "__main__":
    main()
