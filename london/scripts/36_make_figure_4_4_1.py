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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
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
FIGURE_STEM = FIGURE_DIR / "fig_04_04_01_standardised_accessibility_deficits"

INK = "#252827"
TEXT = "#414644"
MUTED = "#747A77"
FRAME = "#3B403E"
GRID = "#D9DDDA"
BOROUGH = "#9CA29F"
POPULATION = "#1D5B78"
CELLS = "#D96A43"

DEFICIT_CMAP = LinearSegmentedColormap.from_list(
    "standardised_deficit",
    ["#173B69", "#4F91BE", "#C4E0E7", "#F7F7F5", "#F3C4AD", "#D35E42", "#86172F"],
)
DEFICIT_NORM = Normalize(vmin=-2.0, vmax=2.0, clip=True)

OUTCOMES = [
    {
        "key": "domain_count",
        "residual": "deficit_resid_domain_count",
        "observed": "domains_15min_count",
        "predicted": "oof_pred_domain_count",
        "label": "Domains\nreached",
    },
    {
        "key": "mean_time",
        "residual": "deficit_resid_mean_time",
        "observed": "equal_domain_mean_time_min",
        "predicted": "oof_pred_mean_time",
        "label": "Mean walking\ntime",
    },
    {
        "key": "facility_count",
        "residual": "deficit_resid_facility_count",
        "observed": "total_distinct_domain_facilities_15min",
        "predicted": "oof_pred_facility_count",
        "label": "Reachable\nfacilities",
    },
]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 10.2,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.edgecolor": FRAME,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax: plt.Axes, letter: str, map_panel: bool = True) -> None:
    kwargs = {}
    if map_panel:
        kwargs["bbox"] = {
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
            "pad": 0.6,
        }
    ax.text(
        0.014,
        0.986,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=17.0,
        fontweight="bold",
        color=INK,
        zorder=10,
        **kwargs,
    )


def load_data() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    data = gpd.read_file(PREDICTION_PATH, layer=PREDICTION_LAYER)
    boroughs = gpd.read_file(BOROUGHS_PATH).to_crs(data.crs)
    london = gpd.read_file(LONDON_PATH).to_crs(data.crs)
    required = {"cell_id", "population_2024"}
    for outcome in OUTCOMES:
        required.update(
            {outcome["residual"], outcome["observed"], outcome["predicted"]}
        )
    missing = sorted(required.difference(data.columns))
    if missing:
        raise RuntimeError(f"Missing prediction columns: {missing}")
    if len(data) != 6672 or data["cell_id"].nunique() != 6672:
        raise RuntimeError("Expected 6,672 unique Greater London grid cells")
    return data, boroughs, london


def add_standardised_deficits(data: gpd.GeoDataFrame) -> dict[str, float]:
    rmse: dict[str, float] = {}
    for outcome in OUTCOMES:
        observed = data[outcome["observed"]].to_numpy(dtype=float)
        predicted = data[outcome["predicted"]].to_numpy(dtype=float)
        value = float(np.sqrt(np.mean(np.square(observed - predicted))))
        if not np.isfinite(value) or value <= 0:
            raise RuntimeError(f"Invalid OOF RMSE for {outcome['key']}: {value}")
        rmse[outcome["key"]] = value
        data[f"std_deficit_{outcome['key']}"] = (
            data[outcome["residual"]].to_numpy(dtype=float) / value
        )
    return rmse


def draw_map(
    ax: plt.Axes,
    data: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
    column: str,
    letter: str,
) -> None:
    data.plot(
        column=column,
        ax=ax,
        cmap=DEFICIT_CMAP,
        norm=DEFICIT_NORM,
        linewidth=0,
        zorder=1,
    )
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.22, zorder=3)
    london.boundary.plot(ax=ax, color=INK, linewidth=0.82, zorder=4)
    minx, miny, maxx, maxy = london.total_bounds
    pad_x = (maxx - minx) * 0.012
    pad_y = (maxy - miny) * 0.012
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_axis_off()
    add_scale_bar_and_north_arrow(ax)
    panel_letter(ax, letter)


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
        color=INK,
        linewidth=1.35,
        solid_capstyle="butt",
        zorder=9,
    )[0]
    scale_line.set_path_effects(halo)
    for tick_x in (scale_x0, scale_x1):
        tick = ax.plot(
            [tick_x, tick_x],
            [scale_y - tick_height / 2, scale_y + tick_height / 2],
            color=INK,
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
        fontsize=11.0,
        color=INK,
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
        color=INK,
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
        fontsize=11.8,
        color=INK,
        zorder=10,
    )
    north_text.set_path_effects(halo)


def deficit_shares(data: gpd.GeoDataFrame) -> tuple[np.ndarray, np.ndarray]:
    population = data["population_2024"].to_numpy(dtype=float)
    total_population = float(np.nansum(population))
    if total_population <= 0:
        raise RuntimeError("Allocated population denominator is not positive")
    cell_shares = []
    population_shares = []
    for outcome in OUTCOMES:
        mask = data[f"std_deficit_{outcome['key']}"] > 1.0
        cell_shares.append(100.0 * float(mask.mean()))
        population_shares.append(
            100.0 * float(np.nansum(population[mask])) / total_population
        )
    return np.asarray(cell_shares), np.asarray(population_shares)


def draw_share_panel(
    ax: plt.Axes,
    cell_shares: np.ndarray,
    population_shares: np.ndarray,
) -> None:
    y = np.arange(len(OUTCOMES))[::-1]
    maximum = float(max(cell_shares.max(), population_shares.max()))
    x_max = max(20.0, np.ceil((maximum + 5.0) / 5.0) * 5.0)

    for y_value, cell_share, population_share in zip(
        y, cell_shares, population_shares
    ):
        ax.plot(
            [cell_share, population_share],
            [y_value, y_value],
            color="#AEB4B1",
            linewidth=1.25,
            zorder=1,
        )
    ax.scatter(
        cell_shares,
        y,
        s=55,
        marker="s",
        facecolor=CELLS,
        edgecolor="white",
        linewidth=0.75,
        zorder=3,
    )
    ax.scatter(
        population_shares,
        y,
        s=59,
        marker="o",
        facecolor=POPULATION,
        edgecolor="white",
        linewidth=0.75,
        zorder=4,
    )

    label_offset = x_max * 0.018
    for y_value, value in zip(y, cell_shares):
        ax.text(
            value + label_offset,
            y_value - 0.12,
            f"{value:.1f}",
            ha="left",
            va="top",
            fontsize=9.5,
            color=CELLS,
            fontweight="bold",
        )
    for y_value, value in zip(y, population_shares):
        ax.text(
            value + label_offset,
            y_value + 0.12,
            f"{value:.1f}",
            ha="left",
            va="bottom",
            fontsize=9.5,
            color=POPULATION,
            fontweight="bold",
        )

    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks(y, [outcome["label"] for outcome in OUTCOMES])
    ax.set_xlabel("Share with deficit > 1 OOF RMSE (%)", labelpad=7)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(axis="x", direction="out", length=3, width=0.7)
    ax.tick_params(axis="y", length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(FRAME)
    ax.spines["bottom"].set_linewidth(0.85)
    panel_letter(ax, "D", map_panel=False)

    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markersize=7.0,
            markerfacecolor=CELLS,
            markeredgecolor="white",
            label="Grid cells",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=7.2,
            markerfacecolor=POPULATION,
            markeredgecolor="white",
            label="Allocated population",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.165),
        ncol=2,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.35,
        borderaxespad=0,
        fontsize=10.0,
    )


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data, boroughs, london = load_data()
    rmse = add_standardised_deficits(data)
    cell_shares, population_shares = deficit_shares(data)

    fig = plt.figure(figsize=(7.65, 7.05), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.035,
        right=0.985,
        bottom=0.165,
        top=0.985,
        wspace=0.30,
        hspace=0.075,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])
    d_position = ax_d.get_position()
    ax_d.set_position(
        [
            d_position.x0 + 0.032,
            d_position.y0,
            d_position.width - 0.032,
            d_position.height,
        ]
    )

    draw_map(ax_a, data, boroughs, london, "std_deficit_domain_count", "A")
    draw_map(ax_b, data, boroughs, london, "std_deficit_mean_time", "B")
    draw_map(ax_c, data, boroughs, london, "std_deficit_facility_count", "C")
    draw_share_panel(ax_d, cell_shares, population_shares)

    cbar_ax = fig.add_axes([0.085, 0.135, 0.345, 0.018])
    colorbar = fig.colorbar(
        ScalarMappable(norm=DEFICIT_NORM, cmap=DEFICIT_CMAP),
        cax=cbar_ax,
        orientation="horizontal",
        ticks=[-2, -1, 0, 1, 2],
        extend="both",
        extendfrac=0.035,
    )
    colorbar.ax.tick_params(length=3.0, width=0.65, labelsize=9.8, pad=2)
    colorbar.outline.set_edgecolor(FRAME)
    colorbar.outline.set_linewidth(0.75)
    colorbar.set_label(
        "OOF deficit (RMSE units; positive = worse)",
        labelpad=4,
        fontsize=10.5,
    )

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[36] wrote {png_path}")
    print(f"[36] wrote {pdf_path}")
    for outcome, cell_share, population_share in zip(
        OUTCOMES, cell_shares, population_shares
    ):
        print(
            f"[36] {outcome['key']}: RMSE={rmse[outcome['key']]:.6f}; "
            f">1 RMSE cells={cell_share:.2f}%; population={population_share:.2f}%"
        )


if __name__ == "__main__":
    main()
