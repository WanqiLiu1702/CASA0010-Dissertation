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
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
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
FIGURE_STEMS = [
    FIGURE_DIR / "fig_04_02_02_domain_walking_times_1_to_3",
    FIGURE_DIR / "fig_04_02_03_domain_walking_times_4_to_6",
    FIGURE_DIR / "fig_04_02_04_domain_walking_times_7_to_9",
]

DOMAIN_SPECS = [
    ("shopping_supply", "Shopping and supply"),
    ("dining_social", "Food and dining"),
    ("basic_healthcare", "Basic healthcare"),
    ("education_learning", "Education and learning"),
    ("green_public_space", "Green public space"),
    ("sports_recreation", "Sports and recreation"),
    ("culture_community", "Culture and community"),
    ("daily_public_services", "Daily public services"),
    ("public_transport", "Public transport"),
]

TEXT = "#454846"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"
TIME_LIMIT = 15.0


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13.0,
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_map(
    ax: plt.Axes,
    access: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
    domain: str,
    label: str,
    letter: str,
    cmap,
    norm,
) -> None:
    data = access[[f"domain_{domain}_time_min", "geometry"]].copy()
    data["_time"] = (
        data[f"domain_{domain}_time_min"]
        .fillna(TIME_LIMIT)
        .clip(lower=0, upper=TIME_LIMIT)
    )
    data.plot(
        ax=ax,
        column="_time",
        cmap=cmap,
        norm=norm,
        linewidth=0,
        rasterized=True,
    )
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.16, alpha=0.72, zorder=4)
    london.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.72, zorder=5)
    ax.set_axis_off()
    ax.text(
        0.015,
        1.018,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=16,
        fontweight="bold",
        color=BOUNDARY,
    )
    ax.text(
        0.085,
        1.018,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15.5,
        fontweight="normal",
        color=BOUNDARY,
    )


def add_shared_scale_bar_and_north_arrow(
    fig: plt.Figure, reference_ax: plt.Axes, length_km: int = 20
) -> None:
    y_reference = reference_ax.get_ylim()[0]
    p0 = reference_ax.transData.transform((reference_ax.get_xlim()[0], y_reference))
    p1 = reference_ax.transData.transform(
        (reference_ax.get_xlim()[0] + length_km * 1000, y_reference)
    )
    f0 = fig.transFigure.inverted().transform(p0)
    f1 = fig.transFigure.inverted().transform(p1)
    scale_width = f1[0] - f0[0]

    scale_x0 = 0.028
    scale_x1 = scale_x0 + scale_width
    scale_y = 0.092
    tick_height = 0.009
    fig.add_artist(
        Line2D(
            [scale_x0, scale_x1],
            [scale_y, scale_y],
            transform=fig.transFigure,
            color=BOUNDARY,
            linewidth=1.45,
            solid_capstyle="butt",
            zorder=10,
        )
    )
    for tick_x in (scale_x0, scale_x1):
        fig.add_artist(
            Line2D(
                [tick_x, tick_x],
                [scale_y - tick_height / 2, scale_y + tick_height / 2],
                transform=fig.transFigure,
                color=BOUNDARY,
                linewidth=1.45,
                zorder=10,
            )
        )
    fig.text(
        (scale_x0 + scale_x1) / 2,
        scale_y + 0.008,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=13.5,
        color=BOUNDARY,
    )

    north_x = 0.962
    north_y0 = 0.072
    north_y1 = 0.116
    arrow = FancyArrowPatch(
        (north_x, north_y0),
        (north_x, north_y1),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.45,
        color=BOUNDARY,
        zorder=10,
    )
    fig.add_artist(arrow)
    fig.text(
        north_x,
        north_y1 + 0.004,
        "N",
        ha="center",
        va="bottom",
        fontsize=14.5,
        color=BOUNDARY,
    )


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER)
    boroughs = gpd.read_file(BOROUGH_PATH, layer="london_boroughs").to_crs(access.crs)
    london = gpd.read_file(BOUNDARY_PATH, layer="greater_london").to_crs(access.crs)

    cmap = mpl.colormaps["RdYlBu_r"]
    norm = Normalize(vmin=0.0, vmax=TIME_LIMIT, clip=True)

    for group_index, figure_stem in enumerate(FIGURE_STEMS):
        group = DOMAIN_SPECS[group_index * 3 : (group_index + 1) * 3]
        fig, axes = plt.subplots(3, 1, figsize=(8.2, 10.35), facecolor="white")
        for ax, (domain, label), letter in zip(axes, group, "ABC", strict=True):
            draw_map(
                ax,
                access,
                boroughs,
                london,
                domain,
                label,
                letter,
                cmap,
                norm,
            )

        fig.subplots_adjust(
            left=0.025,
            right=0.975,
            top=0.975,
            bottom=0.125,
            hspace=0.105,
        )
        add_shared_scale_bar_and_north_arrow(fig, axes[0])

        colorbar_ax = fig.add_axes([0.22, 0.025, 0.56, 0.018])
        colorbar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=colorbar_ax,
            orientation="horizontal",
            ticks=[0, 3, 6, 9, 12, 15],
        )
        colorbar.ax.set_xticklabels(["0", "3", "6", "9", "12", "15+"])
        colorbar.set_label(
            "Nearest domain access time (minutes)", labelpad=5, fontsize=14.5
        )
        colorbar.outline.set_linewidth(0.65)
        colorbar.ax.tick_params(length=3.5, width=0.65, pad=3, labelsize=14.0)

        png_path = figure_stem.with_suffix(".png")
        pdf_path = figure_stem.with_suffix(".pdf")
        fig.savefig(
            png_path,
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.04,
        )
        fig.savefig(
            pdf_path,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.04,
        )
        plt.close(fig)
        print(f"[27] wrote {png_path}")
        print(f"[27] wrote {pdf_path}")


if __name__ == "__main__":
    main()
