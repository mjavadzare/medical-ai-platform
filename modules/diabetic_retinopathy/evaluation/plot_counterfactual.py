"""Compare held-out lesion detection with paired changes in fusion scores."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports" / "counterfactual"
INK = "#163348"
ARMS = {
    "fusion": "Clean training",
    "augment": "Augmentation",
    "guarded": "Contrast guard",
    "consistent": "Guard + consistency",
}
COLORS = ["#788e9d", "#1e8a79", "#bf7b30", "#6855a0"]


def plot():
    sites = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))["sites"]
    stress = json.loads((ROOT / "training.json").read_text(encoding="utf8"))["stress"]
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.45]}
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.72, bottom=0.28, wspace=0.27)
    fig.text(
        0.035,
        0.9,
        "How stable are the predictions under a new image shift?",
        size=20,
        weight="bold",
        color=INK,
    )
    fig.text(0.035, 0.82, "Held-out IDRiD lesions", weight="bold", size=13, color=INK)
    fig.text(0.635, 0.82, "External patients", weight="bold", size=13, color=INK)
    for j, (metric, label) in enumerate(
        [("macro_ap", "Macro AP  ↑"), ("positive_drift", "Positive tile drift  ↓")]
    ):
        ax = axes[j]
        ax.set_title(label, color=INK, size=12, pad=10)
        for i, name in enumerate(ARMS):
            val = np.mean([r["compound"][metric] for r in stress[name]])
            ax.barh(i, val, color=COLORS[i], height=0.52)
            ax.text(val + 0.005, i, f"{val:.3f}", va="center", color=INK, size=10)
        ax.set_yticks(range(4), list(ARMS.values()) if j == 0 else [])
        ax.set_ylim(3.55, -0.55)
        ax.set_xlim(0, 0.61 if j == 0 else 0.255)
    ax = axes[2]
    ax.set_title("Mean absolute score change  ↓", color=INK, size=12, pad=10)
    for site, offset in zip(["eyepacs", "tianjin", "odir"], range(3), strict=True):
        for i, name in enumerate(ARMS):
            val = sites[site]["compound"][name]["mae"]
            ax.bar(offset + (i - 1.5) * 0.19, val, width=0.17, color=COLORS[i])
    ax.set_xticks(range(3), ["EyePACS", "Tianjin", "ODIR"])
    for j, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y" if j == 2 else "x", color="#e1e9ee")
        ax.tick_params(length=0, pad=6, labelcolor=INK)
    fig.text(
        0.035,
        0.133,
        "Combined color, blur and JPEG stress. Tile drift measures the mean absolute change on annotated positives.",
        color=INK,
        size=10.5,
    )
    fig.text(
        0.035,
        0.071,
        "Five paired seeds. External stress changes the local branch only, with 64 patients per site and fixed DINOv3 embeddings.",
        color=INK,
        size=10.5,
    )
    fig.savefig(ROOT / "comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    plot()
