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
from matplotlib.patches import FancyArrowPatch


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
FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_01_03_equal_domain_accessibility_score"

TEXT = "#454846"
MUTED = "#747A77"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 16.0,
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


def draw_boundaries(
    ax: plt.Axes, boroughs: gpd.GeoDataFrame, london: gpd.GeoDataFrame
) -> None:
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.20, alpha=0.78, zorder=4)
    london.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.95, zorder=5)
    ax.set_axis_off()


def add_scale_bar_and_north_arrow(ax: plt.Axes, length_km: int = 20) -> None:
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


def plot_score_map(
    fig: plt.Figure,
    ax: plt.Axes,
    access: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
) -> None:
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(vmin=0, vmax=100)
    access.plot(
        ax=ax,
        column="equal_domain_score",
        cmap=cmap,
        norm=norm,
        linewidth=0,
        rasterized=True,
    )
    draw_boundaries(ax, boroughs, london)
    add_scale_bar_and_north_arrow(ax)
    box = ax.get_position()
    colorbar_ax = fig.add_axes(
        [box.x0 + box.width * 0.12, box.y0 - 0.05, box.width * 0.76, 0.021]
    )
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=[0, 20, 40, 60, 80, 100],
    )
    colorbar.set_label(
        "Equal-domain distance-decay score (0-100)",
        labelpad=7,
        fontsize=21.5,
    )
    colorbar.outline.set_linewidth(0.9)
    colorbar.ax.tick_params(length=4.5, width=0.9, pad=3, labelsize=19)
def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER)
    boroughs = gpd.read_file(BOROUGH_PATH, layer="london_boroughs").to_crs(access.crs)
    london = gpd.read_file(BOUNDARY_PATH, layer="greater_london").to_crs(access.crs)

    fig, ax = plt.subplots(
        figsize=(11.2, 7.6),
        gridspec_kw={"left": 0.025, "right": 0.995, "bottom": 0.16, "top": 0.985},
        facecolor="white",
    )
    plot_score_map(fig, ax, access, boroughs, london)

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[25] wrote {png_path}")
    print(f"[25] wrote {pdf_path}")


if __name__ == "__main__":
    main()
