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
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import FancyArrowPatch, Patch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

ACCESS_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
ACCESS_LAYER = "square_500m_nine_domain_accessibility"
BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
BOUNDARY_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"
COUNT_TABLE_PATH = OUTPUTS / "tables" / "multidomain" / "nine_domain_count_distribution.csv"

FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
MAPS_STEM = FIGURE_DIR / "fig_04_01_01_london_nine_domain_accessibility_maps"
DIAGRAMS_STEM = FIGURE_DIR / "fig_04_01_02_london_nine_domain_accessibility_diagrams"

TEXT = "#454846"
MUTED = "#747A77"
GRID = "#D9DDDA"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"
BLUE = "#5A9DBB"
ORANGE = "#E79B68"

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

def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16.0,
            "axes.titlesize": 19.0,
            "axes.titleweight": "semibold",
            "axes.labelsize": 18.0,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.06,
        1.015,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=22,
        fontweight="bold",
        color=BOUNDARY,
    )


def draw_boundaries(
    ax: plt.Axes, boroughs: gpd.GeoDataFrame, london: gpd.GeoDataFrame
) -> None:
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.20, alpha=0.78, zorder=4)
    london.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.95, zorder=5)
    ax.set_axis_off()


def add_scale_bar_and_north_arrow(ax: plt.Axes, length_km: int = 20) -> None:
    """Add publication-scale cartographic aids without covering London."""
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    halo = [pe.Stroke(linewidth=4.0, foreground="white"), pe.Normal()]

    scale_x0 = x_min + 0.045 * x_span
    scale_x1 = scale_x0 + length_km * 1000
    scale_y = y_min + 0.055 * y_span
    tick_height = 0.018 * y_span
    scale_line = ax.plot(
        [scale_x0, scale_x1],
        [scale_y, scale_y],
        color=BOUNDARY,
        linewidth=2.0,
        solid_capstyle="butt",
        zorder=9,
    )[0]
    scale_line.set_path_effects(halo)
    for tick_x in (scale_x0, scale_x1):
        tick = ax.plot(
            [tick_x, tick_x],
            [scale_y - tick_height / 2, scale_y + tick_height / 2],
            color=BOUNDARY,
            linewidth=2.0,
            zorder=9,
        )[0]
        tick.set_path_effects(halo)
    scale_text = ax.text(
        (scale_x0 + scale_x1) / 2,
        scale_y + 0.018 * y_span,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=19,
        color=BOUNDARY,
        zorder=10,
    )
    scale_text.set_path_effects(halo)

    north_x = x_min + 0.945 * x_span
    north_y0 = y_min + 0.045 * y_span
    north_y1 = y_min + 0.135 * y_span
    arrow = FancyArrowPatch(
        (north_x, north_y0),
        (north_x, north_y1),
        arrowstyle="-|>",
        mutation_scale=22,
        linewidth=2.0,
        color=BOUNDARY,
        zorder=9,
    )
    arrow.set_path_effects(halo)
    ax.add_patch(arrow)
    north_text = ax.text(
        north_x,
        north_y1 + 0.010 * y_span,
        "N",
        ha="center",
        va="bottom",
        fontsize=20,
        color=BOUNDARY,
        zorder=10,
    )
    north_text.set_path_effects(halo)


def add_horizontal_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable,
    label: str,
    ticks,
    ticklabels=None,
) -> None:
    box = ax.get_position()
    colorbar_ax = fig.add_axes(
        [box.x0 + box.width * 0.10, box.y0 - 0.042, box.width * 0.80, 0.020]
    )
    colorbar = fig.colorbar(mappable, cax=colorbar_ax, orientation="horizontal", ticks=ticks)
    if ticklabels is not None:
        colorbar.ax.set_xticklabels(ticklabels)
    colorbar.set_label(label, labelpad=7, fontsize=22)
    colorbar.outline.set_linewidth(0.9)
    colorbar.ax.tick_params(length=4.5, width=0.9, pad=3, labelsize=19)


def map_domain_count(
    fig: plt.Figure,
    ax: plt.Axes,
    access: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
) -> None:
    # Warm sequential palette, following the reference convention for
    # category-diversity maps: higher domain counts are darker red.
    cmap = mpl.colormaps["YlOrRd"].resampled(10)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1), cmap.N)
    access.plot(
        ax=ax,
        column="domains_15min_count",
        cmap=cmap,
        norm=norm,
        linewidth=0,
        rasterized=True,
    )
    draw_boundaries(ax, boroughs, london)
    add_scale_bar_and_north_arrow(ax)
    panel_letter(ax, "A")
    add_horizontal_colorbar(
        fig,
        ax,
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        "Number of domains",
        range(10),
    )


def map_mean_walking_time(
    fig: plt.Figure,
    ax: plt.Axes,
    access: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
) -> None:
    # Resolve the main 0--15 minute range continuously so within-threshold
    # spatial differences remain visible. Values above 15 minutes share the
    # upper colour and are identified explicitly on the colour bar.
    cmap = mpl.colormaps["RdBu_r"]
    norm = mpl.colors.Normalize(vmin=0, vmax=15, clip=True)
    access.plot(
        ax=ax,
        column="equal_domain_mean_time_min",
        cmap=cmap,
        norm=norm,
        linewidth=0,
        rasterized=True,
    )
    draw_boundaries(ax, boroughs, london)
    add_scale_bar_and_north_arrow(ax)
    panel_letter(ax, "B")
    add_horizontal_colorbar(
        fig,
        ax,
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        "Equal-domain mean walking time (minutes)",
        [0, 3, 6, 9, 12, 15],
        ["0", "3", "6", "9", "12", "15+"],
    )


def plot_count_distribution(
    ax: plt.Axes, distribution: pd.DataFrame, letter: str = "A"
) -> None:
    x = distribution["domains_15min_count"].to_numpy(dtype=float)
    width = 0.38
    ax.bar(
        x - width / 2,
        distribution["grid_cell_share_pct"],
        width=width,
        color=BLUE,
        label="Grid cells",
        zorder=3,
    )
    ax.bar(
        x + width / 2,
        distribution["population_share_pct"],
        width=width,
        color=ORANGE,
        label="Allocated population",
        zorder=3,
    )
    panel_letter(ax, letter)
    ax.set_xlabel("Number of domains reachable within 15 minutes")
    ax.set_ylabel("Share of London total (%)")
    ax.set_xticks(range(10))
    ax.set_xlim(-0.65, 9.65)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=16.5, length=5, width=0.9)
    ax.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Patch(facecolor=BLUE, label="Grid cells"),
            Patch(facecolor=ORANGE, label="Allocated population"),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.245),
        ncol=2,
        fontsize=20,
        handlelength=1.5,
        handleheight=1.0,
        handletextpad=0.65,
        columnspacing=1.5,
    )


def plot_threshold_curve(
    ax: plt.Axes, access: gpd.GeoDataFrame, letter: str = "B"
) -> None:
    time_columns = [f"domain_{domain}_time_min" for domain in DOMAINS]
    times = access[time_columns].to_numpy(dtype=float)
    finite_all = np.isfinite(times).all(axis=1)
    completion_time = np.full(len(access), np.inf, dtype=float)
    completion_time[finite_all] = np.max(times[finite_all], axis=1)
    population = (
        access["population_2024"].fillna(0).clip(lower=0).to_numpy(dtype=float)
    )
    population_total = population.sum()
    thresholds = np.linspace(0, 60, 601)
    cell_share = np.array(
        [(completion_time <= threshold).mean() * 100 for threshold in thresholds]
    )
    population_share = np.array(
        [
            population[completion_time <= threshold].sum() / population_total * 100
            for threshold in thresholds
        ]
    )

    ax.plot(
        thresholds,
        cell_share,
        color=BLUE,
        linewidth=2.2,
        label="Grid cells",
        zorder=3,
    )
    ax.plot(
        thresholds,
        population_share,
        color=ORANGE,
        linewidth=2.2,
        label="Allocated population",
        zorder=4,
    )
    marker_thresholds = np.array([10.0, 15.0, 20.0])
    marker_cells = np.interp(marker_thresholds, thresholds, cell_share)
    marker_population = np.interp(marker_thresholds, thresholds, population_share)
    ax.scatter(
        marker_thresholds,
        marker_cells,
        s=34,
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    ax.scatter(
        marker_thresholds,
        marker_population,
        s=34,
        color=ORANGE,
        edgecolor="white",
        linewidth=0.7,
        zorder=5,
    )
    panel_letter(ax, letter)
    ax.set_xlabel("Walking-time threshold (minutes)")
    ax.set_ylabel("Share reaching all nine domains (%)")
    ax.set_xticks([0, 5, 10, 15, 20, 30, 45, 60])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    ax.tick_params(axis="both", labelsize=16.5, length=5, width=0.9)
    ax.grid(color=GRID, linewidth=0.65, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.245),
        ncol=2,
        fontsize=20,
        handlelength=2.4,
        handletextpad=0.65,
        labelspacing=0.55,
        columnspacing=1.5,
    )


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER)
    boroughs = gpd.read_file(BOROUGH_PATH, layer="london_boroughs").to_crs(access.crs)
    london = gpd.read_file(BOUNDARY_PATH, layer="greater_london").to_crs(access.crs)
    distribution = pd.read_csv(COUNT_TABLE_PATH)

    maps_fig = plt.figure(figsize=(10.8, 12.5), facecolor="white")
    maps_grid = maps_fig.add_gridspec(
        2,
        1,
        hspace=0.23,
        left=0.025,
        right=0.995,
        bottom=0.075,
        top=0.985,
    )
    map_axes = [
        maps_fig.add_subplot(maps_grid[0, 0]),
        maps_fig.add_subplot(maps_grid[1, 0]),
    ]
    map_domain_count(maps_fig, map_axes[0], access, boroughs, london)
    map_mean_walking_time(maps_fig, map_axes[1], access, boroughs, london)

    diagrams_fig = plt.figure(figsize=(14.0, 6.3), facecolor="white")
    diagrams_grid = diagrams_fig.add_gridspec(
        1,
        2,
        wspace=0.24,
        left=0.075,
        right=0.990,
        bottom=0.300,
        top=0.940,
    )
    diagram_axes = [
        diagrams_fig.add_subplot(diagrams_grid[0, 0]),
        diagrams_fig.add_subplot(diagrams_grid[0, 1]),
    ]
    plot_count_distribution(diagram_axes[0], distribution, letter="A")
    plot_threshold_curve(diagram_axes[1], access, letter="B")

    for figure, stem in ((maps_fig, MAPS_STEM), (diagrams_fig, DIAGRAMS_STEM)):
        png_path = stem.with_suffix(".png")
        pdf_path = stem.with_suffix(".pdf")
        figure.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
        figure.savefig(pdf_path, facecolor="white", bbox_inches="tight")
        plt.close(figure)
        print(f"[24] wrote {png_path}")
        print(f"[24] wrote {pdf_path}")


if __name__ == "__main__":
    main()
