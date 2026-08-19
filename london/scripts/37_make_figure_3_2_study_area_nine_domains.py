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
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
BOUNDARY_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"
BUFFER_PATH = PROCESSED / "boundaries" / "greater_london_buffer_3km.gpkg"
SERVICE_DIR = PROCESSED / "multidomain" / "services_buffer_3km"
PARK_SITE_PATH = (
    PROCESSED
    / "services_buffer_3km"
    / "greenspace_sites_public_park_london_buffer_3km.gpkg"
)

FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEMS = [
    FIGURE_DIR / "fig_03_02_01_service_domains_1_to_3",
    FIGURE_DIR / "fig_03_02_02_service_domains_4_to_6",
    FIGURE_DIR / "fig_03_02_03_service_domains_7_to_9",
]

TEXT = "#454846"
BOUNDARY = "#252827"
BOROUGH = "#A7ACA9"
BUFFER = "#5A9DBB"
BUFFER_FILL = "#FAFAF8"

DOMAIN_SPECS = [
    ("Shopping and supply", ["food_retail"], "#005A8D", 2.0, 0.62, 7_457, "point"),
    ("Food and dining", ["dining_social"], "#B84A00", 1.2, 0.50, 17_159, "point"),
    ("Basic healthcare", ["gp_primary_care", "pharmacy"], "#A64D85", 3.0, 0.72, 3_071, "point"),
    ("Education and learning", ["primary_school", "early_years"], "#007A59", 2.6, 0.68, 5_475, "point"),
    ("Green public space", ["public_park"], "#2F8FC0", 0.0, 0.48, 11_194, "polygon"),
    ("Sports and recreation", ["leisure_centre", "play_sports_ground"], "#B97900", 1.2, 0.50, 17_981, "point"),
    ("Culture and community", ["library", "community_culture"], "#6E1745", 2.8, 0.70, 3_042, "point"),
    ("Daily public services", ["daily_public_services"], "#27206F", 2.0, 0.62, 6_337, "point"),
    ("Public transport", ["public_transport"], "#247B70", 1.0, 0.44, 22_717, "point"),
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15.0,
            "font.weight": "normal",
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def load_layer(layer_name: str, crs) -> gpd.GeoDataFrame:
    path = SERVICE_DIR / f"{layer_name}.gpkg"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = gpd.read_file(path).to_crs(crs)
    if frame.empty or not frame.geometry.geom_type.eq("Point").all():
        raise RuntimeError(f"Unexpected geometry in {path}")
    return frame


def load_domain(layers: list[str], crs) -> gpd.GeoDataFrame:
    frames = [load_layer(layer, crs) for layer in layers]
    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs=crs,
    )
    return combined


def draw_panel(
    ax: plt.Axes,
    letter: str,
    label: str,
    points: gpd.GeoDataFrame,
    color: str,
    marker_size: float,
    alpha: float,
    display_kind: str,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    buffer: gpd.GeoDataFrame,
    bounds,
) -> None:
    buffer.plot(
        ax=ax,
        facecolor=BUFFER_FILL,
        edgecolor=BUFFER,
        linewidth=0.9,
        linestyle=(0, (4, 2.5)),
        zorder=0,
    )
    if display_kind == "polygon":
        points.plot(
            ax=ax,
            facecolor=color,
            edgecolor=color,
            linewidth=0.12,
            alpha=alpha,
            rasterized=True,
            zorder=2,
        )
    else:
        points.plot(
            ax=ax,
            color=color,
            markersize=marker_size,
            alpha=alpha,
            linewidth=0,
            rasterized=True,
            zorder=2,
        )
    boroughs.boundary.plot(
        ax=ax,
        color=BOROUGH,
        linewidth=0.24,
        alpha=0.84,
        zorder=3,
    )
    boundary.boundary.plot(ax=ax, color=BOUNDARY, linewidth=1.05, zorder=4)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.text(
        0.012,
        1.004,
        f"{letter}  {label}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=17.0,
        fontweight="normal",
        color=BOUNDARY,
        zorder=10,
        clip_on=False,
    )


def add_shared_north_arrow_and_scale(
    fig: plt.Figure, reference_ax: plt.Axes, bounds
) -> None:
    fig.canvas.draw()
    lower_left = reference_ax.transData.transform((bounds[0], bounds[1]))
    twenty_km = reference_ax.transData.transform((bounds[0] + 20_000, bounds[1]))
    inverse = fig.transFigure.inverted()
    lower_left_figure = inverse.transform(lower_left)
    twenty_km_figure = inverse.transform(twenty_km)
    bar_width = float(twenty_km_figure[0] - lower_left_figure[0])

    x0 = 0.035
    y0 = 0.064
    x1 = x0 + bar_width
    fig.add_artist(
        Line2D(
            [x0, x1],
            [y0, y0],
            transform=fig.transFigure,
            color=BOUNDARY,
            linewidth=2.2,
            solid_capstyle="butt",
        )
    )
    for x in (x0, x1):
        fig.add_artist(
            Line2D(
                [x, x],
                [y0 - 0.004, y0 + 0.004],
                transform=fig.transFigure,
                color=BOUNDARY,
                linewidth=1.8,
            )
        )
    fig.text(
        (x0 + x1) / 2,
        y0 + 0.006,
        "20 km",
        ha="center",
        va="bottom",
        fontsize=16.0,
        fontweight="normal",
        color=BOUNDARY,
    )

    north_x = 0.958
    fig.add_artist(
        FancyArrowPatch(
            (north_x, 0.047),
            (north_x, 0.080),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=20,
            linewidth=1.8,
            facecolor=BOUNDARY,
            edgecolor=BOUNDARY,
        )
    )
    fig.text(
        north_x,
        0.084,
        "N",
        ha="center",
        va="bottom",
        fontsize=17.0,
        fontweight="normal",
        color=BOUNDARY,
    )


def main() -> None:
    configure_style()
    boundary = gpd.read_file(BOUNDARY_PATH, layer="greater_london")
    crs = boundary.crs
    boroughs = gpd.read_file(BOROUGH_PATH, layer="london_boroughs").to_crs(crs)
    buffer = gpd.read_file(BUFFER_PATH, layer="greater_london_buffer_3km").to_crs(crs)
    bounds = buffer.total_bounds

    domains = []
    for label, layers, color, marker_size, alpha, expected_count, display_kind in DOMAIN_SPECS:
        routing_points = load_domain(layers, crs)
        if len(routing_points) != expected_count:
            raise RuntimeError(
                f"{label}: expected {expected_count:,} routing destinations, found {len(routing_points):,}"
            )
        if display_kind == "polygon":
            display = gpd.read_file(
                PARK_SITE_PATH,
                layer="greenspace_sites_public_park_buffer_3km",
            ).to_crs(crs)
            routed_site_ids = set(routing_points["source_record"].astype(str))
            display = display.loc[display["id"].astype(str).isin(routed_site_ids)].copy()
            if len(display) != 2_149 or not display.geometry.geom_type.isin(
                ["Polygon", "MultiPolygon"]
            ).all():
                raise RuntimeError("Expected 2,149 public-park site polygons")
        else:
            display = routing_points
        domains.append((label, display, color, marker_size, alpha, display_kind, len(routing_points)))
        print(
            f"{label}: {len(routing_points):,} routing destinations; "
            f"{len(display):,} displayed {display_kind} features"
        )

    total = sum(routing_count for *_, routing_count in domains)
    if total != 94_433:
        raise RuntimeError(f"Expected 94,433 routing destinations, found {total:,}")

    legend_handles = [
        Line2D([0], [0], color=BOUNDARY, linewidth=2.0, label="Greater London boundary"),
        Line2D([0], [0], color=BOROUGH, linewidth=1.2, label="Borough boundary"),
        Line2D(
            [0],
            [0],
            color=BUFFER,
            linewidth=1.6,
            linestyle=(0, (4, 2.5)),
            label="3 km service and network buffer",
        ),
    ]
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for group_index, figure_stem in enumerate(FIGURE_STEMS):
        group = domains[group_index * 3 : (group_index + 1) * 3]
        fig, axes = plt.subplots(3, 1, figsize=(8.2, 11.4))
        for ax, letter, (
            label,
            points,
            color,
            marker_size,
            alpha,
            display_kind,
            _routing_count,
        ) in zip(axes, "ABC", group, strict=True):
            draw_panel(
                ax,
                letter,
                label,
                points,
                color,
                marker_size,
                alpha,
                display_kind,
                boroughs,
                boundary,
                buffer,
                bounds,
            )

        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.004),
            ncol=3,
            frameon=False,
            fontsize=12.5,
            handlelength=1.6,
            handletextpad=0.42,
            columnspacing=0.85,
        )
        fig.subplots_adjust(
            left=0.025,
            right=0.975,
            top=0.978,
            bottom=0.078,
            hspace=0.070,
        )
        add_shared_north_arrow_and_scale(fig, axes[0], bounds)

        png_path = figure_stem.with_suffix(".png")
        pdf_path = figure_stem.with_suffix(".pdf")
        fig.savefig(png_path, dpi=300, facecolor="white")
        fig.savefig(pdf_path, facecolor="white")
        plt.close(fig)
        print(f"wrote {png_path}")
        print(f"wrote {pdf_path}")
    print(f"total: {total:,}")


if __name__ == "__main__":
    main()
