from __future__ import annotations

import sys
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[2]
LOCAL_PACKAGES = WORKSPACE / "london" / ".python_packages"
sys.path.insert(0, str(LOCAL_PACKAGES))

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle


OUT_DIR = WORKSPACE / "london" / "outputs" / "figures" / "multidomain"
OUT_STEM = OUT_DIR / "fig_03_02_02_analytical_workflow"

W, H = 10.6, 13.70
MARGIN = 0.16
STAGE_W = W - 2 * MARGIN

RED = "#B32035"
RED_DARK = "#8F182B"
INK = "#202020"
MID = "#616161"
LINE = "#C9C9C9"
HEADER = "#ECECEC"
VERY_LIGHT = "#F8F8F8"
WHITE = "#FFFFFF"


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13.0,
        "axes.linewidth": 0.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": WHITE,
    }
)


def rect(ax, x, y, w, h, *, edge=LINE, face=WHITE, lw=0.9, ls="-", z=0):
    patch = Rectangle(
        (x, y),
        w,
        h,
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def line(ax, x1, y1, x2, y2, *, color=LINE, lw=0.8, ls="-", z=1):
    ax.add_line(Line2D([x1, x2], [y1, y2], color=color, linewidth=lw, linestyle=ls, zorder=z))


def stage(ax, y, h, number, title):
    rect(ax, MARGIN, y, STAGE_W, h, edge="#AFAFAF", face=WHITE, lw=1.05, ls=(0, (5, 3)))
    header_h = 0.58
    step_w = 1.20
    rect(ax, MARGIN, y, step_w, header_h, edge=MID, face=MID, lw=0)
    ax.text(
        MARGIN + step_w / 2,
        y + header_h / 2,
        f"STEP {number}",
        ha="center",
        va="center",
        color=WHITE,
        fontsize=15.6,
        fontweight="bold",
    )
    rect(ax, MARGIN + step_w, y, STAGE_W - step_w, header_h, edge=HEADER, face=HEADER, lw=0)
    ax.text(
        MARGIN + step_w + 0.18,
        y + header_h / 2,
        title,
        ha="left",
        va="center",
        color=INK,
        fontsize=18.2,
        fontweight="bold",
    )
    return y + header_h


def card(ax, x, y, w, h, title, *, accent=True, title_size=15.0):
    rect(ax, x, y, w, h, edge=LINE, face=WHITE, lw=0.9)
    if accent:
        line(ax, x, y, x + w, y, color="#9E9E9E", lw=1.15)
    ax.text(
        x + 0.15,
        y + 0.18,
        title,
        ha="left",
        va="top",
        color=INK,
        fontsize=title_size,
        fontweight="bold",
    )


def section_label(ax, x, y, label):
    ax.text(x, y, label.upper(), ha="left", va="top", color=MID, fontsize=11.8, fontweight="bold")


def bullet(ax, x, y, text, *, size=12.5, color=INK, bullet_color=MID, linespacing=1.28):
    ax.text(x, y, "•", ha="left", va="top", color=bullet_color, fontsize=size + 1.0, fontweight="bold")
    ax.text(x + 0.16, y, text, ha="left", va="top", color=color, fontsize=size, linespacing=linespacing)


def arrow(ax, x1, y1, x2, y2, *, color=MID, lw=1.6, mutation=14):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=mutation,
            linewidth=lw,
            color=color,
            shrinkA=1,
            shrinkB=1,
            zorder=5,
        )
    )


def transform_geometry(geom, x, y, w, h, bounds):
    xmin, ymin, xmax, ymax = bounds
    scale = min(w / (xmax - xmin), h / (ymax - ymin))
    ox = x + (w - (xmax - xmin) * scale) / 2
    oy = y + (h - (ymax - ymin) * scale) / 2

    def xy(coords):
        return [(ox + (cx - xmin) * scale, oy + h - (cy - ymin) * scale) for cx, cy in coords]

    if geom.geom_type == "Polygon":
        return [xy(geom.exterior.coords)] + [xy(ring.coords) for ring in geom.interiors]
    if geom.geom_type == "MultiPolygon":
        paths = []
        for polygon in geom.geoms:
            paths.extend(transform_geometry(polygon, x, y, w, h, bounds))
        return paths
    if geom.geom_type == "LineString":
        return [xy(geom.coords)]
    if geom.geom_type == "MultiLineString":
        return [xy(part.coords) for part in geom.geoms]
    return []


def draw_london(ax, x, y, w, h, boundary, buffer_geom, boroughs):
    bounds = buffer_geom.bounds
    for coords in transform_geometry(boundary, x, y, w, h, bounds):
        ax.add_patch(Polygon(coords, closed=True, facecolor=VERY_LIGHT, edgecolor=RED, linewidth=1.15, zorder=1))
    for geom in boroughs.geometry:
        for coords in transform_geometry(geom.boundary, x, y, w, h, bounds):
            xs, ys = zip(*coords)
            ax.plot(xs, ys, color="#B7B7B7", linewidth=0.32, zorder=2)
    for coords in transform_geometry(buffer_geom.boundary, x, y, w, h, bounds):
        xs, ys = zip(*coords)
        ax.plot(xs, ys, color=RED, linewidth=0.8, linestyle=(0, (3, 2)), alpha=0.85, zorder=3)


def icon_basket(ax, x, y, s):
    ax.plot([x, x + s], [y, y], color=RED_DARK, linewidth=1.5)
    ax.plot(
        [x + 0.08 * s, x + 0.22 * s, x + 0.80 * s, x + 0.92 * s],
        [y, y + 0.60 * s, y + 0.60 * s, y],
        color=RED_DARK,
        linewidth=1.5,
    )
    ax.plot([x + 0.26 * s, x + 0.50 * s, x + 0.74 * s], [y, y - 0.33 * s, y], color=RED_DARK, linewidth=1.5)


def icon_cross(ax, x, y, s):
    ax.add_patch(Rectangle((x + 0.35 * s, y), 0.30 * s, s, facecolor=RED, edgecolor=RED))
    ax.add_patch(Rectangle((x, y + 0.35 * s), s, 0.30 * s, facecolor=RED, edgecolor=RED))


def icon_pill(ax, x, y, s):
    ax.plot(
        [x + 0.12 * s, x + 0.88 * s],
        [y + 0.88 * s, y + 0.12 * s],
        color=RED_DARK,
        linewidth=4.0,
        solid_capstyle="round",
    )
    ax.plot([x + 0.46 * s, x + 0.55 * s], [y + 0.54 * s, y + 0.45 * s], color=WHITE, linewidth=1.5)


def icon_tree(ax, x, y, s):
    ax.add_patch(Circle((x + 0.50 * s, y + 0.34 * s), 0.28 * s, facecolor=WHITE, edgecolor=RED_DARK, linewidth=1.4))
    ax.add_patch(Circle((x + 0.30 * s, y + 0.50 * s), 0.23 * s, facecolor=WHITE, edgecolor=RED_DARK, linewidth=1.4))
    ax.add_patch(Circle((x + 0.70 * s, y + 0.50 * s), 0.23 * s, facecolor=WHITE, edgecolor=RED_DARK, linewidth=1.4))
    ax.plot([x + 0.50 * s, x + 0.50 * s], [y + 0.58 * s, y + s], color=RED_DARK, linewidth=1.4)


def service_item(ax, x, y, icon, label):
    size = 0.20
    icon(ax, x, y, size)
    ax.text(x + 0.27, y + 0.10, label, ha="left", va="center", color=INK, fontsize=11.7, fontweight="bold")


def domain_item(ax, x, y, number, label):
    ax.text(x, y, str(number), ha="left", va="top", color=RED, fontsize=10.4, fontweight="bold")
    ax.text(x + 0.16, y, label, ha="left", va="top", color=INK, fontsize=10.4, fontweight="bold")


def draw_network(ax, x, y, w, h):
    points = [
        (x + 0.03 * w, y + 0.70 * h),
        (x + 0.24 * w, y + 0.42 * h),
        (x + 0.45 * w, y + 0.63 * h),
        (x + 0.62 * w, y + 0.18 * h),
        (x + 0.78 * w, y + 0.45 * h),
        (x + 0.97 * w, y + 0.11 * h),
        (x + 0.34 * w, y + 0.08 * h),
        (x + 0.70 * w, y + 0.84 * h),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (1, 6), (6, 3), (2, 7), (7, 4), (0, 2)]
    for a, b in edges:
        ax.plot([points[a][0], points[b][0]], [points[a][1], points[b][1]], color="#A7A7A7", linewidth=1.0)
    for idx in [1, 3, 4]:
        ax.add_patch(Circle(points[idx], 0.022 * w, facecolor=RED, edgecolor=RED))


def numbered_item(ax, x, y, number, text, *, size=12.0):
    ax.text(x, y, str(number), ha="left", va="top", color=RED, fontsize=size + 0.5, fontweight="bold")
    ax.text(x + 0.20, y, text, ha="left", va="top", color=INK, fontsize=size, linespacing=1.15)


def make_figure():
    boundary = gpd.read_file(
        WORKSPACE / "london" / "processed_data" / "boundaries" / "greater_london_boundary.gpkg"
    ).geometry.iloc[0]
    buffer_geom = gpd.read_file(
        WORKSPACE / "london" / "processed_data" / "boundaries" / "greater_london_buffer_3km.gpkg"
    ).geometry.iloc[0]
    boroughs = gpd.read_file(
        WORKSPACE / "london" / "processed_data" / "boundaries" / "london_boroughs.gpkg"
    )

    fig, ax = plt.subplots(figsize=(W, H), dpi=100)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # STEP 1 - Data Collection and Processing
    y1, h1 = 0.14, 5.84
    top1 = stage(ax, y1, h1, 1, "Data Collection and Processing")
    inner_x = MARGIN + 0.18
    gap = 0.15
    box_w = (STAGE_W - 0.36 - gap) / 2
    study_w = 4.55
    domain_x = inner_x + study_w + gap
    domain_w = STAGE_W - 0.36 - gap - study_w
    row1_y, row2_y = top1 + 0.18, top1 + 2.38
    row_h = 2.08
    left_x, right_x = inner_x, inner_x + box_w + gap

    card(ax, left_x, row1_y, study_w, row_h, "Study area and population")
    draw_london(ax, left_x + 0.18, row1_y + 0.53, 1.35, 1.08, boundary, buffer_geom, boroughs)
    section_label(ax, left_x + 1.70, row1_y + 0.54, "Data")
    ax.text(
        left_x + 2.30,
        row1_y + 0.53,
        "Greater London boundary\n2024 allocated population",
        ha="left",
        va="top",
        color=INK,
        fontsize=13.1,
        linespacing=1.12,
    )
    section_label(ax, left_x + 1.70, row1_y + 1.08, "Process")
    ax.text(
        left_x + 1.70,
        row1_y + 1.36,
        "6,672 boundary-clipped 500 m cells\n3 km service and network buffer\nOne representative origin per cell",
        ha="left",
        va="top",
        color=INK,
        fontsize=11.6,
        linespacing=1.07,
    )

    card(ax, domain_x, row1_y, domain_w, row_h, "Nine service domains")
    section_label(ax, domain_x + 0.15, row1_y + 0.54, "Data")
    domain_item(ax, domain_x + 0.67, row1_y + 0.54, 1, "Shopping and supply")
    domain_item(ax, domain_x + 0.67, row1_y + 0.78, 2, "Food and dining")
    domain_item(ax, domain_x + 0.67, row1_y + 1.02, 3, "Basic healthcare")
    domain_item(ax, domain_x + 0.67, row1_y + 1.26, 4, "Education and learning")
    domain_item(ax, domain_x + 0.67, row1_y + 1.50, 5, "Green public space")
    domain_item(ax, domain_x + 2.93, row1_y + 0.54, 6, "Sports and recreation")
    domain_item(ax, domain_x + 2.93, row1_y + 0.78, 7, "Culture and community")
    domain_item(ax, domain_x + 2.93, row1_y + 1.02, 8, "Daily public services")
    domain_item(ax, domain_x + 2.93, row1_y + 1.26, 9, "Public transport")
    ax.text(
        domain_x + 0.15,
        row1_y + 1.82,
        "13 validated facility layers within the 3 km buffer",
        ha="left",
        va="top",
        color=MID,
        fontsize=9.9,
        linespacing=1.08,
    )

    row2_h = 2.65
    walk_w = 3.35
    morph_x = left_x + walk_w + gap
    morph_w = STAGE_W - 0.36 - gap - walk_w
    card(ax, left_x, row2_y, walk_w, row2_h, "Walking network")
    section_label(ax, left_x + 0.15, row2_y + 0.58, "Data")
    ax.text(left_x + 0.78, row2_y + 0.57, "OSM pedestrian network", ha="left", va="top", color=INK, fontsize=12.4)
    draw_network(ax, left_x + 0.22, row2_y + 1.18, 1.18, 0.82)
    section_label(ax, left_x + 1.62, row2_y + 1.12, "Process")
    ax.text(
        left_x + 1.62,
        row2_y + 1.45,
        "Walkable ways within\n3 km buffer\nBNG projection\nLargest connected\ncomponent",
        ha="left",
        va="top",
        color=INK,
        fontsize=11.6,
        linespacing=1.06,
    )

    card(ax, morph_x, row2_y, morph_w, row2_h, "Urban morphology and context")
    section_label(ax, morph_x + 0.15, row2_y + 0.54, "Data")
    ax.text(
        morph_x + 0.78,
        row2_y + 0.53,
        "Population · OSM buildings · walking network\nPOIs · GLA town centres · income deprivation",
        ha="left",
        va="top",
        color=INK,
        fontsize=11.3,
        linespacing=1.08,
    )
    section_label(ax, morph_x + 0.15, row2_y + 0.99, "Process")
    ax.text(morph_x + 1.03, row2_y + 0.98, "Derive factors and context for each 500 m cell", ha="left", va="top", color=INK, fontsize=11.5)
    section_label(ax, morph_x + 0.15, row2_y + 1.30, "Core factors")
    numbered_item(ax, morph_x + 0.15, row2_y + 1.60, 1, "Log population density", size=12.0)
    numbered_item(ax, morph_x + 3.42, row2_y + 1.60, 2, "Building coverage ratio", size=12.0)
    numbered_item(
        ax,
        morph_x + 0.15,
        row2_y + 1.94,
        3,
        "Log mean topological\nstreet-segment length after\ncollapsing degree-two nodes",
        size=11.7,
    )
    numbered_item(
        ax,
        morph_x + 3.42,
        row2_y + 1.94,
        4,
        "Log 800 m local\nwalking-network reach",
        size=11.7,
    )

    # Arrow 1 -> 2
    arrow(ax, W / 2, y1 + h1 + 0.04, W / 2, y1 + h1 + 0.37, lw=2.2, mutation=18)

    # STEP 2 - Accessibility Measurement and Data Integration
    y2, h2 = 6.39, 2.41
    top2 = stage(ax, y2, h2, 2, "Accessibility Measurement and Data Integration")
    gap2 = 0.13
    x2 = MARGIN + 0.18
    card_w2 = (STAGE_W - 0.36 - 2 * gap2) / 3
    card_y2, card_h2 = top2 + 0.18, 1.42
    titles2 = ["Network routing", "Layer-to-domain aggregation", "Integrated outcomes (cell ID)"]
    for idx, title in enumerate(titles2):
        title_size = 14.1 if idx == 0 else 12.8
        card(ax, x2 + idx * (card_w2 + gap2), card_y2, card_w2, card_h2, title, title_size=title_size)
    bullet(ax, x2 + 0.15, card_y2 + 0.58, "Route 6,672 origins to destinations", size=11.5)
    bullet(ax, x2 + 0.15, card_y2 + 0.98, "Shortest paths + connectors\nat 80 m/min", size=12.0)

    x2b = x2 + card_w2 + gap2
    bullet(ax, x2b + 0.15, card_y2 + 0.55, "Nearest times for 13 layers", size=11.4)
    bullet(ax, x2b + 0.15, card_y2 + 0.87, "Aggregate constituent layers\nwithin nine domains", size=11.3)
    bullet(ax, x2b + 0.15, card_y2 + 1.24, "Equal weight across domains", size=11.1)

    x2c = x2 + 2 * (card_w2 + gap2)
    bullet(ax, x2c + 0.15, card_y2 + 0.55, "Domains within 15 min (0–9)", size=11.4)
    bullet(ax, x2c + 0.15, card_y2 + 0.87, "Equal-domain mean walking time", size=11.1)
    bullet(ax, x2c + 0.15, card_y2 + 1.19, "Distinct facilities within 15 min", size=11.1)

    arrow(ax, x2 + card_w2 + 0.015, card_y2 + 0.88, x2b - 0.015, card_y2 + 0.88, color=MID, lw=1.0, mutation=9)
    arrow(ax, x2b + card_w2 + 0.015, card_y2 + 0.88, x2c - 0.015, card_y2 + 0.88, color=MID, lw=1.0, mutation=9)
    # Arrow 2 -> 3
    arrow(ax, W / 2, y2 + h2 + 0.04, W / 2, y2 + h2 + 0.37, lw=2.2, mutation=18)

    # STEP 3 - Statistical, spatial, robustness and validation analysis
    y3, h3 = 9.24, 4.30
    top3 = stage(ax, y3, h3, 3, "Statistical, Spatial and Validation Analysis")
    row3a, row3b = top3 + 0.18, top3 + 2.02
    box_h3 = 1.65
    cards3 = [
        (left_x, row3a, "4.1 London-wide accessibility", 13.5),
        (right_x, row3a, "4.2 Service domains and nearby choice", 12.4),
        (left_x, row3b, "4.3 Morphology associations and spatial prediction", 12.0),
        (right_x, row3b, "4.4 Accessibility deficits and domain relationships", 11.8),
    ]
    for x, y, title, title_size in cards3:
        card(ax, x, y, box_w, box_h3, title, title_size=title_size)

    bullet(ax, left_x + 0.15, row3a + 0.58, "Map domain count + equal-domain mean time", size=11.2)
    bullet(ax, left_x + 0.15, row3a + 0.91, "Compare grid-cell and population-weighted distributions", size=10.6)
    bullet(ax, left_x + 0.15, row3a + 1.24, "Trace all-nine coverage across time thresholds", size=11.0)

    bullet(ax, right_x + 0.15, row3a + 0.58, "Compare 15-minute access across nine domains", size=11.0)
    bullet(ax, right_x + 0.15, row3a + 0.91, "Map service-domain walking times", size=11.2)
    bullet(ax, right_x + 0.15, row3a + 1.24, "Measure distinct facilities reachable within 15 min", size=10.8)

    bullet(ax, left_x + 0.15, row3b + 0.58, "Estimate standardised spatial-error associations", size=10.9)
    bullet(ax, left_x + 0.15, row3b + 0.91, "Fit one GLM for each accessibility outcome", size=11.0)
    bullet(
        ax,
        left_x + 0.15,
        row3b + 1.24,
        "Evaluate five-fold spatial-block OOF predictions\nand held-out calibration",
        size=10.7,
    )

    bullet(ax, right_x + 0.15, row3b + 0.58, "Scale aggregate OOF deficits by RMSE", size=10.9)
    bullet(ax, right_x + 0.15, row3b + 0.91, "Measure residual spatial autocorrelation", size=10.9)
    bullet(ax, right_x + 0.15, row3b + 1.24, "Compare cross-domain correlations + borough profiles", size=10.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEM.with_suffix(".svg"), format="svg", bbox_inches=None)
    fig.savefig(OUT_STEM.with_suffix(".pdf"), format="pdf", bbox_inches=None)
    fig.savefig(OUT_STEM.with_suffix(".png"), format="png", dpi=300, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    make_figure()
