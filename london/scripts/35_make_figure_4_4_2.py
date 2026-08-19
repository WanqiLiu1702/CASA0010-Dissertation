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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle


LONDON = ROOT / "london"
TABLE_DIR = LONDON / "outputs" / "tables" / "nine_domain_models"
FIGURE_DIR = LONDON / "outputs" / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_04_02_cross_domain_residual_configurations"

CORRELATION_PATH = TABLE_DIR / "domain_residual_spearman.csv"
BOROUGH_PATH = TABLE_DIR / "borough_domain_residuals.csv"

INK = "#252827"
TEXT = "#414644"
FRAME = "#3B403E"
GRID = "#D9DDDA"

DIVERGING = LinearSegmentedColormap.from_list(
    "residual_diverging",
    ["#173B69", "#4F91BE", "#C4E0E7", "#F7F7F5", "#F3C4AD", "#D35E42", "#86172F"],
)

DOMAINS = [
    "shopping_supply",
    "dining_social",
    "basic_healthcare",
    "education_learning",
    "green_public_space",
    "sports_recreation",
    "culture_community",
    "daily_public_services",
    "public_transport",
]

LABELS = {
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

SHORT = {
    "shopping_supply": "Shopping",
    "dining_social": "Dining",
    "basic_healthcare": "Healthcare",
    "education_learning": "Education",
    "green_public_space": "Green space",
    "sports_recreation": "Sports",
    "culture_community": "Culture",
    "daily_public_services": "Public services",
    "public_transport": "Transport",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.edgecolor": FRAME,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_frame(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)


def panel_letter(fig: plt.Figure, x: float, y: float, letter: str) -> None:
    fig.text(x, y, letter, fontsize=16.5, fontweight="bold", color=INK)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    correlation = pd.read_csv(CORRELATION_PATH, index_col=0).loc[DOMAINS, DOMAINS]
    boroughs = pd.read_csv(BOROUGH_PATH)
    if correlation.shape != (9, 9):
        raise RuntimeError("Unexpected residual correlation matrix")
    if len(boroughs) != 33 * 9 or boroughs["borough"].nunique() != 33:
        raise RuntimeError("Unexpected borough-domain residual table")
    return correlation, boroughs


def draw_correlation(
    fig: plt.Figure,
    ax: plt.Axes,
    colorbar_ax: plt.Axes,
    correlation: pd.DataFrame,
) -> None:
    n = len(DOMAINS)
    norm = Normalize(vmin=-0.6, vmax=0.6)
    for row in range(n):
        for column in range(n):
            value = float(correlation.iloc[row, column])
            if row == column:
                ax.add_patch(
                    Rectangle(
                        (column, row),
                        1,
                        1,
                        facecolor="#F0F1F0",
                        edgecolor="white",
                        linewidth=0.7,
                    )
                )
                continue
            color = DIVERGING(norm(value))
            if column > row:
                ax.add_patch(
                    Rectangle(
                        (column, row),
                        1,
                        1,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=0.7,
                    )
                )
                text_color = "white" if abs(value) >= 0.43 else INK
                ax.text(
                    column + 0.5,
                    row + 0.5,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold" if abs(value) >= 0.4 else "normal",
                    color=text_color,
                )
            else:
                ax.add_patch(
                    Rectangle(
                        (column, row),
                        1,
                        1,
                        facecolor="white",
                        edgecolor=GRID,
                        linewidth=0.55,
                    )
                )
                radius = 0.10 + 0.62 * np.sqrt(abs(value) / 0.6) / 2
                ax.add_patch(
                    Circle(
                        (column + 0.5, row + 0.5),
                        radius=radius,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )

    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n) + 0.5, [SHORT[item] for item in DOMAINS])
    ax.set_yticks(np.arange(n) + 0.5, [SHORT[item] for item in DOMAINS])
    ax.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
        length=0,
        pad=4,
    )
    ax.tick_params(axis="y", length=0, pad=3)
    plt.setp(ax.get_xticklabels(), rotation=37, ha="left", rotation_mode="anchor")
    style_frame(ax)

    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=DIVERGING),
        cax=colorbar_ax,
        orientation="vertical",
        ticks=[-0.6, -0.3, 0.0, 0.3, 0.6],
    )
    colorbar.set_label("Spearman correlation", labelpad=5, fontsize=9.0)
    colorbar.ax.tick_params(labelsize=8.0, length=2.5, width=0.6)
    colorbar.outline.set_edgecolor(FRAME)
    colorbar.outline.set_linewidth(0.7)


def draw_borough_heatmap(
    fig: plt.Figure,
    ax: plt.Axes,
    colorbar_ax: plt.Axes,
    boroughs: pd.DataFrame,
) -> None:
    matrix = boroughs.pivot(
        index="borough",
        columns="domain",
        values="population_weighted_mean_deficit_rmse",
    ).loc[:, DOMAINS]
    matrix = matrix.assign(_mean=matrix.mean(axis=1)).sort_values(
        "_mean", ascending=False
    )
    matrix = matrix.drop(columns="_mean")

    limit = 0.5
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    image = ax.imshow(
        matrix.to_numpy(dtype=float),
        cmap=DIVERGING,
        norm=norm,
        aspect="auto",
        interpolation="none",
        rasterized=True,
    )
    ax.set_xticks(np.arange(len(DOMAINS)), [SHORT[item] for item in DOMAINS])
    ax.set_yticks(np.arange(len(matrix.index)), matrix.index.tolist())
    ax.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
        length=0,
        pad=5,
    )
    ax.tick_params(axis="y", length=0, pad=4, labelsize=8.0)
    plt.setp(ax.get_xticklabels(), rotation=37, ha="left", rotation_mode="anchor")
    ax.set_xticks(np.arange(-0.5, len(DOMAINS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix.index), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)
    style_frame(ax)

    colorbar = fig.colorbar(
        image,
        cax=colorbar_ax,
        orientation="vertical",
        ticks=[-0.5, -0.25, 0.0, 0.25, 0.5],
    )
    colorbar.set_label(
        "Population-weighted mean deficit (RMSE units)",
        labelpad=5,
        fontsize=9.0,
    )
    colorbar.ax.tick_params(labelsize=8.0, length=2.5, width=0.6)
    colorbar.outline.set_edgecolor(FRAME)
    colorbar.outline.set_linewidth(0.7)


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    correlation, boroughs = load_data()

    fig = plt.figure(figsize=(7.6, 9.2), facecolor="white")
    correlation_ax = fig.add_axes([0.235, 0.575, 0.465, 0.384])
    correlation_colorbar_ax = fig.add_axes([0.755, 0.605, 0.026, 0.325])
    borough_ax = fig.add_axes([0.235, 0.055, 0.465, 0.40])
    borough_colorbar_ax = fig.add_axes([0.755, 0.11, 0.026, 0.29])

    draw_correlation(fig, correlation_ax, correlation_colorbar_ax, correlation)
    draw_borough_heatmap(fig, borough_ax, borough_colorbar_ax, boroughs)

    panel_letter(fig, 0.065, 0.975, "A")
    panel_letter(fig, 0.065, 0.505, "B")

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[35] wrote {png_path}")
    print(f"[35] wrote {pdf_path}")


if __name__ == "__main__":
    main()
