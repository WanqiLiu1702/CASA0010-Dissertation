from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


LONDON = ROOT / "london"
TABLE_DIR = LONDON / "outputs" / "tables" / "nine_domain_models"
PERFORMANCE_PATH = TABLE_DIR / "domain_residual_model_performance.csv"
FIGURE_DIR = LONDON / "outputs" / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_04_03_domain_predictive_performance"

TEXT = "#454846"
MUTED = "#747A77"
GRID = "#E1E5E3"
FRAME = "#454A48"
CELL = "#397B9D"
POPULATION = "#D66A4A"
CONNECTOR = "#B9C1BE"

DOMAIN_LABELS = {
    "shopping_supply": "Shopping and supply",
    "dining_social": "Food and dining",
    "basic_healthcare": "Basic healthcare",
    "education_learning": "Education and learning",
    "green_public_space": "Green public space",
    "sports_recreation": "Sports and recreation",
    "culture_community": "Culture and community",
    "daily_public_services": "Daily public services",
    "public_transport": "Public transport",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.2,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.edgecolor": FRAME,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_data() -> pd.DataFrame:
    data = pd.read_csv(PERFORMANCE_PATH)
    required = {"domain", "oof_r2", "population_weighted_oof_r2"}
    missing = required.difference(data.columns)
    if missing:
        raise RuntimeError(f"Missing domain-performance columns: {sorted(missing)}")
    if len(data) != 9 or data["domain"].nunique() != 9:
        raise RuntimeError("Expected one performance row for each of nine domains")
    unknown = set(data["domain"]).difference(DOMAIN_LABELS)
    if unknown:
        raise RuntimeError(f"Unexpected domain identifiers: {sorted(unknown)}")
    data = data.copy()
    data["label_current"] = data["domain"].map(DOMAIN_LABELS)
    data = data.sort_values("oof_r2", ascending=True).reset_index(drop=True)
    return data


def main() -> None:
    configure_style()
    data = load_data()
    y = np.arange(len(data))
    cell = data["oof_r2"].to_numpy(dtype=float)
    population = data["population_weighted_oof_r2"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.10, 4.15))
    for index in range(len(data)):
        ax.plot(
            [population[index], cell[index]],
            [y[index], y[index]],
            color=CONNECTOR,
            linewidth=1.4,
            solid_capstyle="round",
            zorder=1,
        )
    ax.scatter(
        cell,
        y,
        s=34,
        marker="o",
        facecolor=CELL,
        edgecolor="white",
        linewidth=0.55,
        zorder=3,
    )
    ax.scatter(
        population,
        y,
        s=34,
        marker="s",
        facecolor=POPULATION,
        edgecolor="white",
        linewidth=0.55,
        zorder=3,
    )

    for x, yy in zip(cell, y, strict=True):
        ax.text(x + 0.012, yy, f"{x:.3f}", ha="left", va="center", fontsize=7.0, color=TEXT)
    for x, yy in zip(population, y, strict=True):
        ax.text(x - 0.012, yy, f"{x:.3f}", ha="right", va="center", fontsize=7.0, color=TEXT)

    ax.set_xlim(0.25, 0.82)
    ax.set_xticks([0.30, 0.40, 0.50, 0.60, 0.70, 0.80])
    ax.set_ylim(-0.65, len(data) - 0.35)
    ax.set_yticks(y)
    ax.set_yticklabels(data["label_current"])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_xlabel(r"Five-fold spatial-block OOF $R^2$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=CELL, markeredgecolor="white", label="Grid-cell performance"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=POPULATION, markeredgecolor="white", label="Population-weighted performance"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.58, 0.018),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.6,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.315, right=0.982, top=0.975, bottom=0.17)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        kwargs = {"dpi": 300} if suffix == ".png" else {}
        fig.savefig(
            FIGURE_STEM.with_suffix(suffix),
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.035,
            **kwargs,
        )
    plt.close(fig)
    print(f"Wrote {FIGURE_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
