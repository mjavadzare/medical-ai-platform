"""Plot width recovery and robustness from the published GRL results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from modules.diabetic_retinopathy.evaluation.plot_shortcut_audit import (
    INK,
    MUTED,
    ORANGE,
    TEAL,
)

REPORTS = Path(__file__).resolve().parents[3] / "reports/shortcut_mitigation/grl"


def draw(data, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(left=0.21, bottom=0.18, right=0.96, top=0.69, wspace=0.24)
    fig.text(
        0.04,
        0.894,
        "Can a new classifier recover field width after gradient reversal?",
        fontsize=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.82,
        "APTOS   /   Grouped v2 validation   •   560 images   •   Five matched seeds per method   •   Frozen ResNet50 with a 64-unit projection",
        fontsize=10.5,
        color=MUTED,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4ecf0")
        ax.tick_params(length=0, pad=7, colors=MUTED)
        ax.axhline(2.5, color="#ccdbe1", lw=1)
        ax.set_ylim(5.55, -0.55)
    left.set_title("Width prediction", loc="left", weight="bold", color=INK, pad=20)
    right.set_title("Probability drift", loc="left", weight="bold", color=INK, pad=20)
    left.set_xlim(30, 104)
    left.set_xticks([33.333, 50, 65, 80, 95], ["33%", "50%", "65%", "80%", "95%"])
    left.set_xlabel(
        "Balanced accuracy across three width bins", color=MUTED, labelpad=8
    )
    right.set_xlabel(
        "Mean absolute change in percentage points", color=MUTED, labelpad=8
    )
    right.set_yticks([])
    prior = data["methods"][data["prior"]]["mean"]["primary"] * 100
    right.axvline(prior, color=ORANGE, ls="--", lw=1.5)
    labels = []
    for prefix, name in [("plain", "Original"), ("paired", "Mixed + consistency")]:
        for key, strength in [("control", "0"), ("grl05", "0.05"), ("grl20", "0.20")]:
            row = data["methods"][f"{prefix}_{key}"]["mean"]
            y = len(labels)
            labels.append(f"{name}   /   {strength}")
            a, b = [100 * row[k] for k in ("adversary", "hidden_probe")]
            left.plot([a, b], [y, y], lw=2, color="#adbfcb")
            left.scatter(
                a, y, color=ORANGE, marker="s", s=56, zorder=3, edgecolor="white"
            )
            left.scatter(b, y, color=TEAL, s=72, zorder=3, edgecolor="white")
            drift = 100 * row["primary"]
            right.barh(
                y,
                drift,
                height=0.47,
                color=INK if key != "control" else "#8ca0ad",
                zorder=0.5,
            )
            right.text(
                drift + 0.23, y, f"{drift:.2f}", va="center", fontsize=10, color=INK
            )
    left.set_yticks(range(6), labels)
    right.set_xlim(0, 14)
    left.text(
        0,
        1.02,
        "■  Training adversary",
        transform=left.transAxes,
        fontsize=10,
        color=ORANGE,
    )
    left.text(
        0.48,
        1.02,
        "●  Independent probe",
        transform=left.transAxes,
        fontsize=10,
        color=TEAL,
    )
    right.text(
        0,
        1.02,
        f"Dashed line = prior linear selection ({prior:.2f} pp)",
        transform=right.transAxes,
        color=ORANGE,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.026,
        "Row labels give the training recipe and maximum reversal strength. Zero blocks the adversarial gradient. Lower drift means greater stability.",
        color=MUTED,
        fontsize=9.7,
    )
    fig.savefig(output, dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(
        json.loads((REPORTS / "comparison.json").read_text(encoding="utf-8")),
        REPORTS / "comparison.png",
    )
