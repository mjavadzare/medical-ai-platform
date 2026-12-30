"""Display paired changes in subgroup risks for all five student variants."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3] / "reports/risk_kd"
INK = "#18354b"
TEAL = "#00756d"
RUST = "#a53a1b"
LABELS = {
    "fixed": "Fixed penalty",
    "overcall": "Overcall only",
    "joint": "Joint (primary)",
    "tight": "Tighter limit",
    "brier": "Joint + Brier",
}


def draw():
    data = json.loads((ROOT / "transitions.json").read_text(encoding="utf8"))["sites"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    fig.subplots_adjust(
        left=0.235, right=0.93, top=0.79, bottom=0.195, wspace=0.34, hspace=0.52
    )
    fig.text(
        0.035,
        0.93,
        "Fewer severe overcalls came with more misses on EyePACS",
        weight="bold",
        size=19,
        color=INK,
    )
    fig.text(
        0.035,
        0.873,
        "Standalone Atto   /   Change from combined distillation in percentage points   /   Mean and paired 95% interval",
        size=12,
        color=INK,
    )
    for i, (site, n) in enumerate([("eyepacs", "EyePACS"), ("tianjin", "Tianjin")]):
        for j, (metric, title) in enumerate(
            [("overcall_rate", "Overcalls"), ("severe_miss_rate", "Misses")]
        ):
            ax = axes[i, j]
            denom = data[site]["joint"][metric]["n"]
            ax.set_title(
                f"{n}   ·   {title}   (n = {denom:,})",
                color=INK,
                size=13,
                pad=12,
                weight="bold",
            )
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dce6eb")
            ax.axhspan(1.55, 2.45, facecolor="#e8f1f6", zorder=0)
            ax.axvline(0, color=INK, lw=1)
            if j:
                ax.axvline(2, color=RUST, lw=1.5, ls="--")
            ax.set(
                xlim=(-0.45, 6) if j else (-4.5, 0.45),
                ylim=(-0.5, 4.5),
                yticks=range(4, -1, -1),
                yticklabels=list(LABELS.values()) if not j else [],
            )
            ax.tick_params(length=0, pad=8, labelcolor=INK, labelsize=11)
            for y, (arm, _) in enumerate(LABELS.items()):
                record = data[site][arm][metric]
                lo, hi = record["ci95"]
                d = 100 * record["delta"]
                color = RUST if j else TEAL
                ax.plot([100 * lo, 100 * hi], [4 - y] * 2, color=color, lw=2.2)
                ax.scatter(
                    d,
                    4 - y,
                    marker="D" if arm == "joint" else "o",
                    color=color,
                    s=55,
                    zorder=3,
                )
                ax.text(
                    1.025,
                    4 - y,
                    f"{d:+.2f}" if d else "0.00",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=color,
                    weight="bold" if arm == "joint" else "normal",
                    size=11,
                )
    fig.text(
        0.035,
        0.103,
        "The dashed line marks the +2 point miss tolerance. The joint method’s EyePACS interval extends above it.",
        size=11,
        color=INK,
    )
    fig.text(
        0.035,
        0.055,
        "All seven severe Tianjin patients kept the same severe/nonsevere decisions within each seed. The other four comparisons are exploratory.",
        size=10.3,
        color=INK,
    )
    fig.savefig(ROOT / "comparison.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw()
