"""Render site and grade labels on identical unsupervised UMAP coordinates."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import representation_data as data

SITES = ("DeepDRiD", "EyePACS", "Tianjin", "ODIR*")
SITE_COLORS = ("#ba501a", "#286fb5", "#00776a", "#8e4bb8")
GRADE_COLORS = ("#8193a8", "#188466", "#2670cc", "#df7b12", "#ad2246")
INK = "#193750"


def sample(cohorts):
    rng = np.random.default_rng(42)
    selected = [rng.choice(len(c.y), 200, replace=False) for c in cohorts]
    order = rng.permutation(len(selected) * 200)
    sites = np.repeat(np.arange(len(cohorts)), 200)[order]
    grades = np.concatenate([c.y[i] for c, i in zip(cohorts, selected, strict=True)])[
        order
    ]
    values = {
        k: np.vstack([c.x[k][i] for c, i in zip(cohorts, selected, strict=True)])[order]
        for k in data.ENCODERS
    }
    return values, sites, grades


def project(x):
    from umap import UMAP

    return UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        compatibility_layout=True,
        metric="euclidean",
        random_state=42,
        n_jobs=1,
    ).fit_transform(StandardScaler().fit_transform(x))


def draw():
    source, _, targets = data.load()
    values, sites, grades = sample([source[0], *(targets[k] for k in data.SITES)])
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    fig.subplots_adjust(
        left=0.09, right=0.96, top=0.785, bottom=0.123, hspace=0.075, wspace=0.05
    )
    fig.text(
        0.04,
        0.936,
        "How do the frozen retinal features group patients?",
        color=INK,
        weight="bold",
        size=20,
    )
    fig.text(
        0.04,
        0.892,
        "200 patients per cohort   /   One UMAP per encoder   /   Each row shows the same points twice",
        color=INK,
        size=12,
    )
    for j, (title, palette, labels) in enumerate(
        [("Cohort", SITE_COLORS, SITES), ("Reference grade", GRADE_COLORS, range(5))]
    ):
        ax = axes[0, j]
        ax.text(
            0.5,
            1.18,
            title,
            transform=ax.transAxes,
            ha="center",
            size=13,
            weight="bold",
            color=INK,
        )
        handles = [
            Line2D([], [], color=c, label=str(label), ls="", marker="o", ms=7)
            for c, label in zip(palette, labels, strict=True)
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncols=len(handles),
            frameon=False,
            labelcolor=INK,
            handletextpad=0.3,
            columnspacing=1.1,
        )
    for i, (name, label) in enumerate(
        zip(data.ENCODERS, ("ConvNeXt V2 Atto", "DINOv3"), strict=True)
    ):
        coords = project(values[name])
        if coords.shape != (len(grades), 2) or not np.isfinite(coords).all():
            raise ValueError("Invalid projection")
        for j, (ids, colors) in enumerate(
            ((sites, SITE_COLORS), (grades, GRADE_COLORS))
        ):
            ax = axes[i, j]
            ax.scatter(
                *coords.T,
                c=np.asarray(colors)[ids],
                s=22,
                alpha=0.83,
                edgecolors="white",
                linewidths=0.3,
            )
            ax.set_facecolor("#f2f6f9")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if not j:
                ax.set_ylabel(label, weight="bold", size=13, color=INK, labelpad=13)
    fig.text(
        0.04,
        0.068,
        "Positions are comparable within a row only. UMAP uses no grade or site labels during fitting.",
        size=11,
        color=INK,
    )
    fig.text(
        0.04,
        0.032,
        "* ODIR grades come from diagnostic keywords. DeepDRiD uses field one from training patients.",
        size=11,
        color=INK,
    )
    data.OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(data.OUTPUT / "umap.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        draw()
