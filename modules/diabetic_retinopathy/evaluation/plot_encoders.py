"""Plot patient-only contrasts from aggregate results without accessing images."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/encoder_specific"
INK = "#173754"
REFERENCES = {
    "geometry": "Shared geometry",
    "original": "Original training",
    "consistent": "Mixture + consistency",
    "both_frame": "Both frame-heavy",
    "both_filter": "Both filter-heavy",
    "swapped": "Swapped schedules",
}


def draw():
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.subplots_adjust(left=0.235, right=0.97, top=0.75, bottom=0.22, wspace=0.18)
    fig.text(
        0.04,
        0.9,
        "Does encoder-specific training lower patient cost?",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.83,
        "Difference from each comparator under patient-only referral. Negative values favor encoder-specific training.",
        size=11,
        color=INK,
    )
    for j, (site, label, color) in enumerate(
        [("eyepacs", "EyePACS", "#17736c"), ("tianjin", "Tianjin", "#a74721")]
    ):
        block = json.loads((ROOT / (site + ".json")).read_text(encoding="utf8"))[
            "sites"
        ][site]
        ax = axes[j]
        ax.set_title(
            f"{label}   /   {block['sample']['patients']:,} patients",
            color=INK,
            weight="bold",
            pad=12,
        )
        ax.axvline(0, color=INK, lw=1, ls="--")
        ax.set(yticks=[], ylim=(-0.5, 5.5))
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK, length=0, pad=6)
        ax.grid(axis="x", color="#dae2e8", lw=0.75)
        for i, (key, name) in enumerate(REFERENCES.items()):
            data = block["specific_minus"][key]["patient_cost"]
            y = 5 - i
            if j == 0:
                ax.text(
                    -0.04,
                    y,
                    name,
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    color=INK,
                    weight="bold" if i == 0 else "normal",
                    size=11,
                )
            lo, hi = data["ci95"]
            ax.plot([lo, hi], [y, y], color=color, lw=2)
            ax.scatter(data["delta"], y, color=color, s=74 if i == 0 else 42, zorder=3)
        ax.margins(x=0.10)
    fig.text(
        0.04,
        0.085,
        "Points show five-seed averages. Lines show paired 95% intervals from 2,000 patient resamples. Each panel has its own scale.",
        size=10.5,
        color=INK,
    )
    fig.savefig(ROOT / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw()
