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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

DEPTH_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_opportunity_depth_london.gpkg"
)
DEPTH_LAYER = "square_500m_nine_domain_opportunity_depth"
BOROUGHS_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
LONDON_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"
FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_02_03_opportunity_depth"

TEXT = "#454846"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"
BREADTH_CMAP = LinearSegmentedColormap.from_list(
    "facility_breadth",
    ["#F5F7F6", "#D7E9EF", "#9BC8D8", "#559DB8", "#246F94", "#123C63"],
).resampled(10)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15.5,
            "axes.labelsize": 16.5,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        0.0,
        1.018,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=19,
        fontweight="bold",
        color=BOUNDARY,
    )


def draw_boundaries(
    ax: plt.Axes, boroughs: gpd.GeoDataFrame, london: gpd.GeoDataFrame
) -> None:
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.28, zorder=3)
    london.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.75, zorder=4)
    ax.set_axis_off()


def add_scale_bar_and_north_arrow(ax: plt.Axes, length_km: int = 20) -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    halo = [pe.Stroke(linewidth=3.5, foreground="white"), pe.Normal()]

    scale_x0 = x_min + 0.045 * x_span
    scale_x1 = scale_x0 + length_km * 1000
    scale_y = y_min + 0.055 * y_span
    tick_height = 0.018 * y_span
    scale_line = ax.plot(
        [scale_x0, scale_x1],
        [scale_y, scale_y],
        color=BOUNDARY,
        linewidth=1.7,
        solid_capstyle="butt",
        zorder=9,
    )[0]
    scale_line.set_path_effects(halo)
    for tick_x in (scale_x0, scale_x1):
        tick = ax.plot(
            [tick_x, tick_x],
            [scale_y - tick_height / 2, scale_y + tick_height / 2],
            color=BOUNDARY,
            linewidth=1.7,
            zorder=9,
        )[0]
        tick.set_path_effects(halo)
    scale_text = ax.text(
        (scale_x0 + scale_x1) / 2,
        scale_y + 0.018 * y_span,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=14.5,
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
        mutation_scale=18,
        linewidth=1.7,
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
        fontsize=15.5,
        color=BOUNDARY,
        zorder=10,
    )
    north_text.set_path_effects(halo)


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    depth = gpd.read_file(DEPTH_PATH, layer=DEPTH_LAYER)
    boroughs = gpd.read_file(BOROUGHS_PATH).to_crs(depth.crs)
    london = gpd.read_file(LONDON_PATH).to_crs(depth.crs)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.2, 4.8),
        gridspec_kw={
            "left": 0.015,
            "right": 0.985,
            "bottom": 0.17,
            "top": 0.955,
            "wspace": 0.10,
        },
        facecolor="white",
    )

    total = depth["total_distinct_domain_facilities_15min"].astype(float)
    vmax = max(10.0, float(np.nanpercentile(total, 99)))
    warm = mpl.colormaps["YlOrRd"].copy()
    warm.set_under("#FFF8ED")
    norm_a = LogNorm(vmin=1.0, vmax=vmax, clip=False)
    plot_a = depth.assign(_plot_total=total.where(total > 0, 0.5))
    plot_a.plot(
        column="_plot_total",
        ax=axes[0],
        cmap=warm,
        norm=norm_a,
        linewidth=0,
        zorder=1,
    )
    draw_boundaries(axes[0], boroughs, london)
    add_scale_bar_and_north_arrow(axes[0])
    panel_letter(axes[0], "A")
    cbar_a = fig.colorbar(
        ScalarMappable(norm=norm_a, cmap=warm),
        ax=axes[0],
        orientation="horizontal",
        fraction=0.045,
        pad=0.024,
        aspect=26,
    )
    ticks_a = [1, 5, 10, 25, 50, 100, 250, 500]
    ticks_a = [tick for tick in ticks_a if tick <= vmax]
    cbar_a.set_ticks(ticks_a)
    cbar_a.set_ticklabels([str(tick) for tick in ticks_a])
    cbar_a.ax.tick_params(length=3.5, width=0.7, labelsize=12.5)
    cbar_a.outline.set_linewidth(0.7)
    cbar_a.set_label(
        "Distinct facilities reachable\nwithin 15 minutes",
        labelpad=6,
        fontsize=13.5,
        linespacing=1.05,
    )

    bins_b = np.arange(-0.5, 10.5, 1.0)
    norm_b = BoundaryNorm(bins_b, BREADTH_CMAP.N)
    depth.plot(
        column="domains_with_two_facilities_15min",
        ax=axes[1],
        cmap=BREADTH_CMAP,
        norm=norm_b,
        linewidth=0,
        zorder=1,
    )
    draw_boundaries(axes[1], boroughs, london)
    add_scale_bar_and_north_arrow(axes[1])
    panel_letter(axes[1], "B")
    cbar_b = fig.colorbar(
        ScalarMappable(norm=norm_b, cmap=BREADTH_CMAP),
        ax=axes[1],
        orientation="horizontal",
        fraction=0.045,
        pad=0.024,
        aspect=26,
        ticks=np.arange(10),
        boundaries=bins_b,
    )
    cbar_b.ax.tick_params(length=3.5, width=0.7, labelsize=12.5)
    cbar_b.outline.set_linewidth(0.7)
    cbar_b.set_label(
        "Domains with at least two facilities\nwithin 15 minutes",
        labelpad=6,
        fontsize=13.5,
        linespacing=1.05,
    )

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[30] wrote {png_path}")
    print(f"[30] wrote {pdf_path}")


if __name__ == "__main__":
    main()
