from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

FOLD_PATH = PROCESSED / "morphology" / "square_500m_spatial_cv_folds_london.gpkg"
BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
BOUNDARY_PATH = PROCESSED / "boundaries" / "greater_london_boundary.gpkg"

FIGURE_DIR = OUTPUTS / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_03_06_02_spatial_block_validation_design"

TEXT = "#454846"
MUTED = "#747A77"
BOUNDARY = "#252827"
BOROUGH = "#8F9692"
TRAINING = "#B7D2DF"
HELD_OUT = "#D66A4A"
FOLD_COLORS = ["#244F70", "#3E7592", "#659CB2", "#91BBCB", "#C4DAE3"]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.4,
            "axes.titleweight": "normal",
            "text.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_data() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    folds = gpd.read_file(FOLD_PATH, layer="square_500m_spatial_cv_folds")
    if len(folds) != 6_672 or folds["cell_id"].nunique() != 6_672:
        raise RuntimeError("Spatial-fold layer must contain 6,672 unique cells")
    if sorted(folds["spatial_cv_fold"].unique().tolist()) != list(range(5)):
        raise RuntimeError("Expected spatial fold identifiers 0 to 4")
    boroughs = gpd.read_file(BOROUGH_PATH).to_crs(folds.crs)
    boundary = gpd.read_file(BOUNDARY_PATH).to_crs(folds.crs)
    return folds, boroughs, boundary


def draw_boundaries(
    ax: plt.Axes,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
) -> None:
    boroughs.boundary.plot(ax=ax, color=BOROUGH, linewidth=0.20, alpha=0.72, zorder=5)
    boundary.boundary.plot(ax=ax, color=BOUNDARY, linewidth=0.75, zorder=6)
    ax.set_axis_off()


def panel_heading(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        0.01,
        1.013,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="normal",
        color=BOUNDARY,
    )
    ax.text(
        0.085,
        1.013,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        fontweight="normal",
        color=TEXT,
    )


def fold_label_points(folds: gpd.GeoDataFrame) -> dict[int, tuple[float, float]]:
    points: dict[int, tuple[float, float]] = {}
    for fold, subset in folds.groupby("spatial_cv_fold"):
        point = subset.geometry.union_all().representative_point()
        points[int(fold)] = (point.x, point.y)
    return points


def add_scale_and_north(ax: plt.Axes, length_km: int = 20) -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = x_max - x_min
    y_span = y_max - y_min
    halo = [pe.Stroke(linewidth=2.7, foreground="white"), pe.Normal()]

    x0 = x_min + 0.050 * x_span
    x1 = x0 + length_km * 1_000
    y = y_min + 0.026 * y_span
    tick = 0.019 * y_span
    line = ax.plot([x0, x1], [y, y], color=BOUNDARY, linewidth=1.2, zorder=9)[0]
    line.set_path_effects(halo)
    for x in (x0, x1):
        mark = ax.plot([x, x], [y - tick / 2, y + tick / 2], color=BOUNDARY, linewidth=1.2, zorder=9)[0]
        mark.set_path_effects(halo)
    text = ax.text(
        (x0 + x1) / 2,
        y + 0.012 * y_span,
        f"{length_km} km",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=BOUNDARY,
        zorder=10,
    )
    text.set_path_effects(halo)

    north_x = x_min + 0.944 * x_span
    north_y0 = y_min + 0.016 * y_span
    north_y1 = y_min + 0.105 * y_span
    north = FancyArrowPatch(
        (north_x, north_y0),
        (north_x, north_y1),
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=1.1,
        color=BOUNDARY,
        zorder=9,
    )
    north.set_path_effects(halo)
    ax.add_patch(north)
    n_label = ax.text(
        north_x,
        north_y1 + 0.007 * y_span,
        "N",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="normal",
        color=BOUNDARY,
        zorder=10,
    )
    n_label.set_path_effects(halo)


def draw_folds(
    ax: plt.Axes,
    folds: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
) -> None:
    for fold, color in enumerate(FOLD_COLORS):
        folds.loc[folds["spatial_cv_fold"].eq(fold)].plot(
            ax=ax, color=color, edgecolor="none", linewidth=0, zorder=1
        )
    draw_boundaries(ax, boroughs, boundary)
    panel_heading(ax, "A", "Five spatial blocks")
    halo = [pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()]
    for fold, (x, y) in fold_label_points(folds).items():
        text = ax.text(
            x,
            y,
            str(fold + 1),
            ha="center",
            va="center",
            fontsize=9.0,
            fontweight="normal",
            color=BOUNDARY,
            zorder=8,
        )
        text.set_path_effects(halo)
    add_scale_and_north(ax)


def draw_iteration(
    ax: plt.Axes,
    folds: gpd.GeoDataFrame,
    boroughs: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame,
    held_out: int = 0,
) -> None:
    test = folds["spatial_cv_fold"].eq(held_out)
    folds.loc[~test].plot(ax=ax, color=TRAINING, edgecolor="none", linewidth=0, zorder=1)
    folds.loc[test].plot(ax=ax, color=HELD_OUT, edgecolor="none", linewidth=0, zorder=2)
    draw_boundaries(ax, boroughs, boundary)
    panel_heading(ax, "B", "One held-out block per iteration")
    ax.legend(
        handles=[
            Patch(facecolor=TRAINING, edgecolor="none", label="Training blocks"),
            Patch(facecolor=HELD_OUT, edgecolor="none", label="Held-out block"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.010),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.5,
        handlelength=1.25,
        handletextpad=0.5,
    )


def main() -> None:
    configure_style()
    folds, boroughs, boundary = load_data()
    fig, axes = plt.subplots(1, 2, figsize=(6.10, 3.55))
    draw_folds(axes[0], folds, boroughs, boundary)
    draw_iteration(axes[1], folds, boroughs, boundary)
    fig.text(
        0.745,
        0.030,
        "Rotate across all five blocks → one OOF prediction for every grid cell",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.945, bottom=0.125, wspace=0.055)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        kwargs = {"dpi": 300} if suffix == ".png" else {}
        fig.savefig(
            FIGURE_STEM.with_suffix(suffix),
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.035,
            **kwargs,
        )
    plt.close(fig)
    print(f"Wrote {FIGURE_STEM.with_suffix('.png')}")


if __name__ == "__main__":
    main()
