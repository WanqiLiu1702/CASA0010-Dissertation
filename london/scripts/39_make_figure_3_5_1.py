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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

MORPH_PATH = PROCESSED / "morphology" / "square_500m_morphology_base_london.gpkg"
BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
BOUNDARY_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"

FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_03_05_01_core_urban_morphology_variables"

TEXT = "#454846"
MUTED = "#747A77"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"

FORM_CMAP = LinearSegmentedColormap.from_list(
    "urban_form_blue_sequential",
    [
        (0.00, "#EFF5F6"),
        (0.18, "#D9E9ED"),
        (0.40, "#B6D4DE"),
        (0.62, "#82B4C8"),
        (0.82, "#4D89AA"),
        (1.00, "#245B82"),
    ],
)


PANELS = [
    {
        "column": "population_density_km2",
        "letter": "A",
        "title": "Population density",
        "label": "People per km²",
        "vmin": 0.0,
        "vmax": 20_000.0,
        "ticks": [0, 5_000, 10_000, 20_000],
        "ticklabels": ["0", "5,000", "10,000", "≥20,000"],
    },
    {
        "column": "building_coverage_ratio",
        "letter": "B",
        "title": "Building coverage",
        "label": "Building-footprint share",
        "vmin": 0.0,
        "vmax": 0.40,
        "ticks": [0.0, 0.1, 0.2, 0.4],
        "ticklabels": ["0", "0.1", "0.2", "≥0.4"],
    },
    {
        "column": "mean_street_segment_length_m",
        "letter": "C",
        "title": "Topological street-segment length",
        "label": "Mean length (m)",
        "vmin": 0.0,
        "vmax": 400.0,
        "ticks": [0, 50, 100, 200, 400],
        "ticklabels": ["0", "50", "100", "200", "≥400"],
    },
    {
        "column": "local_network_reach_800m_km",
        "letter": "D",
        "title": "Local walking-network reach",
        "label": "Reachable network within 800 m (km)",
        "vmin": 0.0,
        "vmax": 60.0,
        "ticks": [0, 10, 20, 40, 60],
        "ticklabels": ["0", "10", "20", "40", "≥60"],
    },
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "normal",
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_boundaries(
    ax: plt.Axes,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
) -> None:
    boroughs.boundary.plot(
        ax=ax,
        color=BOROUGH,
        linewidth=0.18,
        alpha=0.68,
        zorder=4,
    )
    boundary.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.70, zorder=5)
    ax.set_axis_off()


def add_panel_heading(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        0.01,
        1.012,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="normal",
        color=BOUNDARY,
    )
    ax.text(
        0.090,
        1.012,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.9,
        fontweight="normal",
        color=TEXT,
    )


def add_colorbar(
    fig: plt.Figure,
    cax: plt.Axes,
    norm: Normalize,
    label: str,
    ticks: list[float],
    ticklabels: list[str],
) -> None:
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=FORM_CMAP),
        cax=cax,
        orientation="horizontal",
        ticks=ticks,
    )
    colorbar.ax.set_xticklabels(ticklabels)
    colorbar.ax.tick_params(length=2.0, width=0.5, pad=1.5, labelsize=7.0)
    rendered_ticklabels = colorbar.ax.get_xticklabels()
    if rendered_ticklabels:
        rendered_ticklabels[0].set_horizontalalignment("left")
        rendered_ticklabels[-1].set_horizontalalignment("right")
    colorbar.outline.set_linewidth(0.5)
    cax.set_title(label, fontsize=8.2, pad=3.0, color=TEXT, fontweight="normal")


def add_shared_scale_and_north(ax: plt.Axes, length_km: int = 20) -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    halo = [pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()]

    scale_x0 = x_min + 0.045 * x_span
    scale_x1 = scale_x0 + length_km * 1_000
    scale_y = y_min + 0.022 * y_span
    tick_height = 0.020 * y_span
    line = ax.plot(
        [scale_x0, scale_x1],
        [scale_y, scale_y],
        color=BOUNDARY,
        linewidth=1.25,
        solid_capstyle="butt",
        zorder=9,
    )[0]
    line.set_path_effects(halo)
    for tick_x in (scale_x0, scale_x1):
        tick = ax.plot(
            [tick_x, tick_x],
            [scale_y - tick_height / 2, scale_y + tick_height / 2],
            color=BOUNDARY,
            linewidth=1.25,
            zorder=9,
        )[0]
        tick.set_path_effects(halo)
    scale_text = ax.text(
        (scale_x0 + scale_x1) / 2,
        scale_y + 0.012 * y_span,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=BOUNDARY,
        zorder=10,
    )
    scale_text.set_path_effects(halo)

    north_x = x_min + 0.945 * x_span
    north_y0 = y_min + 0.012 * y_span
    north_y1 = y_min + 0.098 * y_span
    arrow = FancyArrowPatch(
        (north_x, north_y0),
        (north_x, north_y1),
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.15,
        color=BOUNDARY,
        zorder=9,
    )
    arrow.set_path_effects(halo)
    ax.add_patch(arrow)
    north_text = ax.text(
        north_x,
        north_y1 + 0.008 * y_span,
        "N",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="normal",
        color=BOUNDARY,
        zorder=10,
    )
    north_text.set_path_effects(halo)


def plot_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    cax: plt.Axes,
    morph: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    spec: dict[str, object],
) -> None:
    norm = Normalize(vmin=float(spec["vmin"]), vmax=float(spec["vmax"]), clip=True)
    morph.plot(
        ax=ax,
        column=str(spec["column"]),
        cmap=FORM_CMAP,
        norm=norm,
        linewidth=0,
        edgecolor="none",
        zorder=1,
    )
    draw_boundaries(ax, boroughs, boundary)
    add_panel_heading(ax, str(spec["letter"]), str(spec["title"]))
    add_colorbar(
        fig,
        cax,
        norm,
        str(spec["label"]),
        list(spec["ticks"]),
        list(spec["ticklabels"]),
    )


def main() -> None:
    configure_style()
    morph = gpd.read_file(MORPH_PATH)
    boroughs = gpd.read_file(BOROUGH_PATH).to_crs(morph.crs)
    boundary = gpd.read_file(BOUNDARY_PATH).to_crs(morph.crs)

    required = {"cell_id", *(str(spec["column"]) for spec in PANELS)}
    missing = required.difference(morph.columns)
    if missing:
        raise RuntimeError(f"Missing morphology fields: {sorted(missing)}")
    if len(morph) != 6_672 or morph["cell_id"].nunique() != 6_672:
        raise RuntimeError("The morphology map must contain 6,672 unique grid cells")

    fig = plt.figure(figsize=(6.10, 5.55))
    grid = fig.add_gridspec(
        4,
        2,
        height_ratios=[1.0, 0.055, 1.0, 0.055],
        left=0.012,
        right=0.988,
        top=0.965,
        bottom=0.055,
        wspace=0.045,
        hspace=0.33,
    )
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[2, 0]),
        fig.add_subplot(grid[2, 1]),
    ]
    colorbar_axes = [
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[3, 0]),
        fig.add_subplot(grid[3, 1]),
    ]
    for ax, cax, spec in zip(axes, colorbar_axes, PANELS, strict=True):
        plot_panel(fig, ax, cax, morph, boroughs, boundary, spec)

    add_shared_scale_and_north(axes[3], length_km=20)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
