from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


LONDON = ROOT / "london"
FIGURE_DIR = LONDON / "outputs" / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_03_04_01_accessibility_measure_construction"

TEXT = "#454846"
MUTED = "#767C79"
GRID = "#D9DDDB"
THRESHOLD = "#6F7774"
SHADE = "#F2F2F2"
LAYER = "#8D9692"
NEAREST = "#397B9D"
MEAN = "#D66A4A"
WITHIN = "#4A8B78"
OUTSIDE = "#C8CECB"

DOMAINS = [
    "Shopping",
    "Food and dining",
    "Basic healthcare",
    "Education and learning",
    "Green public space",
    "Sports and recreation",
    "Culture and community",
    "Daily public services",
    "Public transport",
]

# Illustrative values are used solely to show how the measures are constructed.
LAYER_TIMES = {
    "Shopping": [("Retail", 6.0)],
    "Food and dining": [("Dining", 8.0)],
    "Basic healthcare": [("GP", 11.0), ("Pharmacy", 7.0)],
    "Education and learning": [("School", 18.0), ("Early years", 12.0)],
    "Green public space": [("Park", 16.0)],
    "Sports and recreation": [("Leisure", 20.0), ("Outdoor", 9.0)],
    "Culture and community": [("Library", 17.0), ("Cultural", 13.0)],
    "Daily public services": [("Services", 21.0)],
    "Public transport": [("Transport", 5.0)],
}

FACILITY_TIMES = {
    "Shopping": [3, 6, 9, 13, 19],
    "Food and dining": [2, 4, 5, 7, 8, 11, 14, 17, 22],
    "Basic healthcare": [7, 11, 14, 20],
    "Education and learning": [5, 12, 18, 23],
    "Green public space": [16, 25],
    "Sports and recreation": [4, 7, 9, 12, 14, 20],
    "Culture and community": [8, 13, 17, 24],
    "Daily public services": [21, 26],
    "Public transport": [2, 3, 5, 6, 8, 10, 12, 13, 14, 16, 18],
}

def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.titlesize": 9.0,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def format_axis(ax: plt.Axes, title: str, show_ylabels: bool) -> None:
    y = np.arange(len(DOMAINS))[::-1]
    ax.set_xlim(0, 30)
    ax.set_ylim(-0.8, len(DOMAINS) - 0.2)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_yticks(y)
    if show_ylabels:
        ax.set_yticklabels(DOMAINS)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax.axvspan(0, 15, color=SHADE, zorder=-1)
    ax.axvline(15, color=THRESHOLD, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax.text(
        15,
        len(DOMAINS) - 0.23,
        "15 min",
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=THRESHOLD,
    )
    ax.set_title(title, loc="left", pad=9, color=TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(TEXT)
    ax.spines["bottom"].set_linewidth(0.7)


def plot_layer_aggregation(ax: plt.Axes) -> tuple[int, float]:
    y_positions = dict(zip(DOMAINS, np.arange(len(DOMAINS))[::-1], strict=True))
    reached = 0
    domain_means: list[float] = []

    for domain in DOMAINS:
        values = LAYER_TIMES[domain]
        times = np.array([time for _, time in values], dtype=float)
        nearest = float(times.min())
        mean = float(times.mean())
        reached += int(nearest <= 15)
        domain_means.append(mean)
        y = float(y_positions[domain])
        layer_y = y + 0.22
        nearest_y = y
        mean_y = y - 0.22

        if len(values) > 1:
            ax.plot(
                [times.min(), times.max()],
                [layer_y, layer_y],
                color=GRID,
                linewidth=0.8,
                zorder=1,
            )

        for layer_index, (_, time) in enumerate(values):
            ax.scatter(
                [time],
                [layer_y],
                s=19,
                marker="o" if layer_index == 0 else "s",
                facecolor="white",
                edgecolor=LAYER,
                linewidth=0.8,
                zorder=3,
            )

        ax.scatter(
            [nearest],
            [nearest_y],
            s=28,
            marker="o",
            facecolor=NEAREST,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
        ax.scatter(
            [mean],
            [mean_y],
            s=29,
            marker="D",
            facecolor=MEAN,
            edgecolor="white",
            linewidth=0.55,
            zorder=6,
        )

    overall_mean = float(np.mean(domain_means))
    return reached, overall_mean


def plot_facility_richness(ax: plt.Axes) -> tuple[int, int]:
    y_positions = dict(zip(DOMAINS, np.arange(len(DOMAINS))[::-1], strict=True))
    total = 0
    at_least_two = 0
    for domain in DOMAINS:
        times = np.array(FACILITY_TIMES[domain], dtype=float)
        within = times <= 15
        count = int(within.sum())
        total += count
        at_least_two += int(count >= 2)
        y = float(y_positions[domain])

        ax.scatter(
            times[~within],
            np.full((~within).sum(), y),
            s=15,
            marker="o",
            facecolor=OUTSIDE,
            edgecolor="none",
            zorder=2,
        )
        ax.scatter(
            times[within],
            np.full(within.sum(), y),
            s=18,
            marker="o",
            facecolor=WITHIN,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        ax.text(
            29.6,
            y,
            str(count),
            ha="right",
            va="center",
            fontsize=6.6,
            color=WITHIN if count else MUTED,
        )

    ax.text(
        29.6,
        len(DOMAINS) - 0.48,
        "n ≤15",
        ha="right",
        va="bottom",
        fontsize=6.4,
        color=MUTED,
    )
    return total, at_least_two


def main() -> None:
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.10, 4.35))
    format_axis(axes[0], "Layer-to-domain aggregation", True)
    format_axis(axes[1], "Facilities reachable within 15 minutes", False)
    reached, overall_mean = plot_layer_aggregation(axes[0])
    total, at_least_two = plot_facility_richness(axes[1])

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=LAYER, label="Constituent layer 1"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="white", markeredgecolor=LAYER, label="Constituent layer 2"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=NEAREST, markeredgecolor="white", label="Nearest domain time"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=MEAN, markeredgecolor="white", label="Domain mean time"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=WITHIN, markeredgecolor="white", label="Facility within 15 min"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=OUTSIDE, markeredgecolor="none", label="Facility beyond 15 min"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.010),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.text(
        0.595,
        0.205,
        "Network walking time from the origin (minutes)",
        ha="center",
        va="center",
        fontsize=8.7,
        color=TEXT,
    )
    fig.text(
        0.335,
        0.155,
        f"{reached}/9 domains reached  ·  equal-domain mean {overall_mean:.1f} min",
        ha="center",
        va="center",
        fontsize=7.3,
        color=TEXT,
    )
    fig.text(
        0.785,
        0.155,
        f"{total} distinct facilities  ·  {at_least_two}/9 domains with ≥2",
        ha="center",
        va="center",
        fontsize=7.3,
        color=TEXT,
    )
    fig.text(
        0.5,
        0.105,
        "Illustrative grid-cell values showing measure construction",
        ha="center",
        va="center",
        fontsize=6.8,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.205, right=0.988, top=0.92, bottom=0.285, wspace=0.16)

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
