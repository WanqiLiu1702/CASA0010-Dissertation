from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

ACCESS_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
ACCESS_LAYER = "square_500m_nine_domain_accessibility"
SUMMARY_PATH = (
    OUTPUTS / "tables" / "multidomain" / "nine_domain_accessibility_summary.csv"
)
FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_02_01_domain_accessibility_comparison"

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

TEXT = "#454846"
MUTED = "#747A77"
GRID = "#D9DDDA"
BOUNDARY = "#252827"
BLUE = "#245B8A"
ORANGE = "#D95F45"

DOMAIN_COLORS = {
    "shopping_supply": "#0072B2",
    "dining_social": "#D55E00",
    "basic_healthcare": "#CC79A7",
    "education_learning": "#009E73",
    "green_public_space": "#56B4E9",
    "sports_recreation": "#E69F00",
    "culture_community": "#882255",
    "daily_public_services": "#332288",
    "public_transport": "#44AA99",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 17.0,
            "axes.labelsize": 17.3,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 16.2,
            "ytick.labelsize": 16.2,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(
    ax: plt.Axes, letter: str, x: float = -0.30, y: float = 1.025
) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=22,
        fontweight="bold",
        color=BOUNDARY,
    )


def prepare_data() -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER)
    summary = pd.read_csv(SUMMARY_PATH)
    summary["label"] = summary["domain"].map(DOMAIN_LABELS)
    if summary["label"].isna().any() or len(summary) != len(DOMAIN_LABELS):
        raise RuntimeError("Unexpected nine-domain summary")
    summary = summary.sort_values("cell_coverage_15min_pct", ascending=True).reset_index(
        drop=True
    )
    return access, summary


def plot_coverage(ax: plt.Axes, summary: pd.DataFrame) -> None:
    y = np.arange(len(summary))
    cell = 100.0 - summary["cell_coverage_15min_pct"].to_numpy(dtype=float)
    population = 100.0 - summary["population_coverage_15min_pct"].to_numpy(
        dtype=float
    )
    bar_height = 0.32

    ax.barh(
        y - 0.18,
        cell,
        height=bar_height,
        color=BLUE,
        edgecolor="white",
        linewidth=0.45,
        label="Grid cells",
        zorder=3,
    )
    ax.barh(
        y + 0.18,
        population,
        height=bar_height,
        color=ORANGE,
        edgecolor="white",
        linewidth=0.45,
        label="Allocated population",
        zorder=3,
    )
    panel_letter(ax, "C", x=-0.60, y=0.92)
    ax.set_yticks(y, summary["label"])
    ax.invert_yaxis()
    ax.set_xlim(0, 35)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax.set_xlabel("15-minute accessibility gap (%)")
    ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=18.2,
        handletextpad=0.45,
        columnspacing=1.2,
    )


def plot_domain_cumulative_curves(
    ax: plt.Axes,
    access: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    weighting: str,
    letter: str,
    show_legend: bool = False,
) -> tuple[list[plt.Line2D], plt.Line2D]:
    domains = summary["domain"].tolist()
    labels = dict(zip(summary["domain"], summary["label"]))
    if weighting not in {"grid_cells", "population"}:
        raise ValueError(f"Unexpected weighting: {weighting}")
    population = access["population_2024"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    population_total = population.sum()
    thresholds = np.linspace(0, 60, 301)
    handles = []

    for domain in domains:
        values = access[f"domain_{domain}_time_min"].to_numpy(dtype=float)
        if weighting == "population":
            shares = np.array(
                [
                    population[np.isfinite(values) & (values <= threshold)].sum()
                    / population_total
                    * 100
                    for threshold in thresholds
                ]
            )
        else:
            shares = np.array(
                [
                    np.count_nonzero(np.isfinite(values) & (values <= threshold))
                    / len(values)
                    * 100
                    for threshold in thresholds
                ]
            )
        color = DOMAIN_COLORS[domain]
        line = ax.plot(
            thresholds,
            shares,
            color=color,
            linewidth=2.3,
            label=labels[domain],
            zorder=3,
        )[0]
        handles.append(line)
        ax.scatter(
            [15.0],
            [float(np.interp(15.0, thresholds, shares))],
            s=38,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )

    threshold_line = ax.axvline(
        15,
        color=MUTED,
        linewidth=1.25,
        linestyle=(0, (4, 3)),
        zorder=2,
        label="15-minute threshold",
    )
    panel_letter(ax, letter)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 5, 10, 15, 20, 30, 45, 60])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Nearest domain access time (minutes)")
    if weighting == "population":
        ax.set_ylabel("Cumulative allocated\npopulation (%)", labelpad=9)
    else:
        ax.set_ylabel("Cumulative grid-cell\nshare (%)", labelpad=9)
    ax.grid(color=GRID, linewidth=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    if show_legend:
        ax.legend(
            handles=handles + [threshold_line],
            frameon=False,
            loc="lower right",
            ncol=2,
            fontsize=14.0,
            handlelength=1.8,
            columnspacing=1.0,
            labelspacing=0.38,
        )
    return handles, threshold_line


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    access, summary = prepare_data()

    fig = plt.figure(figsize=(8.4, 13.0), facecolor="white")
    ax_cells = fig.add_axes([0.12, 0.745, 0.86, 0.235])
    ax_population = fig.add_axes([0.12, 0.455, 0.86, 0.235])
    ax_gap = fig.add_axes([0.285, -0.02, 0.695, 0.26])

    handles, threshold_line = plot_domain_cumulative_curves(
        ax_cells, access, summary, weighting="grid_cells", letter="A"
    )
    plot_domain_cumulative_curves(
        ax_population,
        access,
        summary,
        weighting="population",
        letter="B",
    )
    plot_coverage(ax_gap, summary)
    fig.legend(
        handles=handles + [threshold_line],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.39),
        ncol=3,
        fontsize=18.2,
        handlelength=1.5,
        columnspacing=0.75,
        labelspacing=0.38,
    )

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[26] wrote {png_path}")
    print(f"[26] wrote {pdf_path}")


if __name__ == "__main__":
    main()
