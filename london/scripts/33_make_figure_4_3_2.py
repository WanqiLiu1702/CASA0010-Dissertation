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
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import FancyArrowPatch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

PREDICTION_PATH = (
    PROCESSED / "morphology" / "square_500m_nine_domain_model_predictions_london.gpkg"
)
PREDICTION_LAYER = "square_500m_nine_domain_model_predictions"
BOROUGHS_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
LONDON_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"
FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_03_02_spatial_oof_predictions"
LATEX_IMAGE_PATH = ROOT / "Dissertation_CASA_LaTeX" / "media" / "image37.png"

TEXT = "#454846"
BOUNDARY = "#252827"
BOROUGH = "#9BA29F"

COUNT_CMAP = LinearSegmentedColormap.from_list(
    "domain_count",
    ["#FFF7BC", "#FEC44F", "#F26A36", "#C51B2D", "#800026"],
)
TIME_CMAP = LinearSegmentedColormap.from_list(
    "mean_time",
    ["#173B69", "#4D8FB7", "#A9D4DD", "#FFF2C2", "#EE7A43", "#9E1C32"],
)
FACILITY_CMAP = LinearSegmentedColormap.from_list(
    "facility_count",
    ["#FFF7BC", "#FDD071", "#FC8D3C", "#E43D30", "#8E0829"],
)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.labelsize": 10.4,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_heading(ax: plt.Axes, letter: str, title: str) -> None:
    letter_box = TextArea(
        letter,
        textprops={
            "fontsize": 16.5,
            "fontweight": "bold",
            "color": BOUNDARY,
        },
    )
    title_box = TextArea(
        title,
        textprops={
            "fontsize": 14.5,
            "fontweight": "normal",
            "color": BOUNDARY,
        },
    )
    heading = HPacker(
        children=[letter_box, title_box],
        align="baseline",
        pad=0,
        sep=10,
    )
    ax.add_artist(
        AnchoredOffsetbox(
            loc="lower center",
            child=heading,
            frameon=False,
            bbox_to_anchor=(0.5, 1.012),
            bbox_transform=ax.transAxes,
            borderpad=0,
            pad=0,
        )
    )


def draw_boundaries(
    ax: plt.Axes, boroughs: gpd.GeoDataFrame, london: gpd.GeoDataFrame
) -> None:
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.24, zorder=3)
    london.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.82, zorder=4)
    ax.set_axis_off()


def add_scale_bar_and_north_arrow(ax: plt.Axes, length_km: int = 10) -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    halo = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]

    scale_x0 = x_min + 0.045 * x_span
    scale_x1 = scale_x0 + length_km * 1000
    scale_y = y_min + 0.050 * y_span
    tick_height = 0.018 * y_span
    scale_line = ax.plot(
        [scale_x0, scale_x1],
        [scale_y, scale_y],
        color=BOUNDARY,
        linewidth=1.35,
        solid_capstyle="butt",
        zorder=9,
    )[0]
    scale_line.set_path_effects(halo)
    for tick_x in (scale_x0, scale_x1):
        tick = ax.plot(
            [tick_x, tick_x],
            [scale_y - tick_height / 2, scale_y + tick_height / 2],
            color=BOUNDARY,
            linewidth=1.35,
            zorder=9,
        )[0]
        tick.set_path_effects(halo)
    scale_text = ax.text(
        (scale_x0 + scale_x1) / 2,
        scale_y + 0.017 * y_span,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=11.5,
        color=BOUNDARY,
        zorder=10,
    )
    scale_text.set_path_effects(halo)

    north_x = x_min + 0.948 * x_span
    north_y0 = y_min + 0.040 * y_span
    north_y1 = y_min + 0.130 * y_span
    arrow = FancyArrowPatch(
        (north_x, north_y0),
        (north_x, north_y1),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.35,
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
        fontsize=12.5,
        color=BOUNDARY,
        zorder=10,
    )
    north_text.set_path_effects(halo)


def add_horizontal_colorbar(
    fig: plt.Figure,
    colorbar_ax: plt.Axes,
    cmap,
    norm,
    ticks: list[float],
) -> None:
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar_ax,
        orientation="horizontal",
        ticks=ticks,
    )
    colorbar.ax.tick_params(length=3.2, width=0.7, labelsize=11.5)
    colorbar.outline.set_edgecolor(BOUNDARY)
    colorbar.outline.set_linewidth(0.65)


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = gpd.read_file(PREDICTION_PATH, layer=PREDICTION_LAYER)
    boroughs = gpd.read_file(BOROUGHS_PATH).to_crs(data.crs)
    london = gpd.read_file(LONDON_PATH).to_crs(data.crs)

    required = {
        "oof_pred_domain_count",
        "oof_pred_mean_time",
        "oof_pred_facility_count",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise RuntimeError(f"Missing prediction columns: {missing}")
    if len(data) != 6672 or data["cell_id"].nunique() != 6672:
        raise RuntimeError("Unexpected prediction geography")

    count_norm = Normalize(vmin=0.0, vmax=9.0, clip=True)
    time_norm = Normalize(vmin=0.0, vmax=40.0, clip=True)
    facility_norm = LogNorm(vmin=1.0, vmax=1000.0, clip=True)

    fig = plt.figure(figsize=(8.2, 10.8), facecolor="white")
    axes = [
        fig.add_axes([0.03, 0.748, 0.94, 0.218]),
        fig.add_axes([0.03, 0.418, 0.94, 0.218]),
        fig.add_axes([0.03, 0.088, 0.94, 0.218]),
    ]
    colorbar_axes = [
        fig.add_axes([0.33, 0.704, 0.34, 0.016]),
        fig.add_axes([0.33, 0.374, 0.34, 0.016]),
        fig.add_axes([0.33, 0.044, 0.34, 0.016]),
    ]

    panels = [
        (
            axes[0],
            "A",
            "Domains reachable within 15 minutes",
            "oof_pred_domain_count",
            COUNT_CMAP,
            count_norm,
            [0, 3, 6, 9],
        ),
        (
            axes[1],
            "B",
            "Equal-domain mean walking time (minutes)",
            "oof_pred_mean_time",
            TIME_CMAP,
            time_norm,
            [0, 10, 20, 30, 40],
        ),
        (
            axes[2],
            "C",
            "Distinct facilities reachable within 15 minutes",
            "oof_pred_facility_count",
            FACILITY_CMAP,
            facility_norm,
            [1, 10, 100, 1000],
        ),
    ]

    for ax, colorbar_ax, panel in zip(axes, colorbar_axes, panels, strict=True):
        _, letter, title, column, cmap, norm, ticks = panel
        data.plot(
            column=column,
            ax=ax,
            cmap=cmap,
            norm=norm,
            linewidth=0,
            rasterized=True,
            zorder=1,
        )
        draw_boundaries(ax, boroughs, london)
        add_scale_bar_and_north_arrow(ax)
        panel_heading(ax, letter, title)
        add_horizontal_colorbar(fig, colorbar_ax, cmap, norm, ticks)

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    fig.savefig(LATEX_IMAGE_PATH, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[33] wrote {png_path}")
    print(f"[33] wrote {pdf_path}")
    print(f"[33] wrote {LATEX_IMAGE_PATH}")


if __name__ == "__main__":
    main()
