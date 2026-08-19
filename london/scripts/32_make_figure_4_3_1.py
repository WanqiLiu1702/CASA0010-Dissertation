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
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from statsmodels.nonparametric.smoothers_lowess import lowess


LONDON = ROOT / "london"
MODEL_DIR = LONDON / "outputs" / "tables" / "nine_domain_models"
SEM_PATH = MODEL_DIR / "spatial_error_coefficients.csv"
PERFORMANCE_PATH = MODEL_DIR / "model_performance.csv"
OOF_PATH = MODEL_DIR / "oof_predictions.csv"
FIGURE_DIR = LONDON / "outputs" / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_03_01_morphology_model_results"
LATEX_IMAGE_PATH = ROOT / "Dissertation_CASA_LaTeX" / "media" / "image38.png"

INK = "#252827"
TEXT = "#3F4442"
MUTED = "#747A77"
GRID = "#E1E4E2"
BAND = "#F1F2F1"
FIT = "#D45D3F"
ONE_TO_ONE = "#626865"
FRAME = "#383D3B"

PREDICTORS = [
    "population_density_log1p",
    "building_coverage_ratio",
    "mean_street_segment_length_log1p",
    "local_network_reach_800m_log1p",
]
PREDICTOR_LABELS = {
    "population_density_log1p": "Population density (log)",
    "building_coverage_ratio": "Building coverage ratio",
    "mean_street_segment_length_log1p": "Topological segment\nlength (log)",
    "local_network_reach_800m_log1p": "Local network reach,\n800 m (log)",
}

OUTCOMES = ["domain_count", "mean_time", "facility_count"]
OUTCOME_LABELS = {
    "domain_count": "Domains reached",
    "mean_time": "Mean walking time (log)",
    "facility_count": "Reachable facilities (log1p)",
}
COEFFICIENT_TITLES = {
    "domain_count": "Domains reachable\nwithin 15 minutes",
    "mean_time": "Equal-domain mean\nwalking time (log)",
    "facility_count": "Distinct facilities\nwithin 15 minutes (log1p)",
}
COLORS = {
    "domain_count": "#2E6F9E",
    "mean_time": "#D65F45",
    "facility_count": "#3E8B73",
}
MARKERS = {"domain_count": "o", "mean_time": "s", "facility_count": "^"}

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "point_density",
    ["#DCEEF2", "#96C7D2", "#4C8EAE", "#245A82", "#163B63"],
)

VALIDATION = {
    "domain_count": {
        "observed": "domains_15min_count",
        "predicted": "oof_pred_domain_count",
        "x_label": "Predicted domains",
        "y_label": "Observed domains",
        "ticks": [0, 3, 6, 9],
        "limits": (0.0, 9.0),
        "transform": "identity",
        "frac": 0.22,
    },
    "mean_time": {
        "observed": "equal_domain_mean_time_min",
        "predicted": "oof_pred_mean_time",
        "x_label": "Predicted minutes",
        "y_label": "Observed minutes",
        "ticks": [0, 15, 30, 45, 60],
        "limits": (0.0, 60.0),
        "transform": "identity",
        "frac": 0.20,
    },
    "facility_count": {
        "observed": "total_distinct_domain_facilities_15min",
        "predicted": "oof_pred_facility_count",
        "x_label": "Predicted facilities",
        "y_label": "Observed facilities",
        "ticks": [0, 10, 100, 1000],
        "limits": (0.0, 1800.0),
        "transform": "log1p",
        "frac": 0.18,
    },
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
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


def style_frame(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME)
        spine.set_linewidth(0.85)
    ax.tick_params(direction="out", length=3.0, width=0.7)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sem = pd.read_csv(SEM_PATH)
    sem = sem.loc[
        sem["outcome"].isin(OUTCOMES) & sem["term"].isin(PREDICTORS)
    ].copy()
    expected = {(outcome, predictor) for outcome in OUTCOMES for predictor in PREDICTORS}
    observed = set(zip(sem["outcome"], sem["term"]))
    if observed != expected:
        raise RuntimeError("Unexpected spatial-error coefficient table")

    performance = pd.read_csv(PERFORMANCE_PATH)
    performance = performance.loc[
        performance["model"].eq("form_core")
        & performance["outcome"].isin(OUTCOMES)
    ].copy()
    if len(performance) != 3:
        raise RuntimeError("Unexpected core-model performance table")

    oof = pd.read_csv(OOF_PATH)
    required = {
        item
        for outcome in OUTCOMES
        for item in (VALIDATION[outcome]["observed"], VALIDATION[outcome]["predicted"])
    }
    missing = sorted(required.difference(oof.columns))
    if missing:
        raise RuntimeError(f"Missing OOF columns: {missing}")
    return sem, performance, oof


def draw_coefficient_model(
    ax: plt.Axes,
    sem: pd.DataFrame,
    outcome: str,
    show_y_labels: bool,
) -> None:
    base_y = np.arange(len(PREDICTORS))[::-1]
    for index, y_position in enumerate(base_y):
        if index % 2 == 1:
            ax.axhspan(
                y_position - 0.5,
                y_position + 0.5,
                facecolor=BAND,
                edgecolor="none",
                zorder=-2,
            )

    subset = sem.loc[sem["outcome"].eq(outcome)].set_index("term").loc[PREDICTORS]
    estimate = subset["coefficient_sd"].to_numpy(dtype=float)
    low = subset["ci_low"].to_numpy(dtype=float)
    high = subset["ci_high"].to_numpy(dtype=float)
    ax.errorbar(
        estimate,
        base_y,
        xerr=[estimate - low, high - estimate],
        fmt=MARKERS[outcome],
        color=COLORS[outcome],
        ecolor=COLORS[outcome],
        elinewidth=1.55,
        capsize=3.6,
        capthick=1.25,
        markersize=7.4,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=3,
    )
    for y_position, value in zip(base_y, estimate):
        ax.text(
            value,
            y_position + 0.19,
            f"{value:+.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=COLORS[outcome],
            zorder=4,
        )

    ax.axvline(0, color=ONE_TO_ONE, linewidth=1.0, zorder=1)
    ax.set_xlim(-0.64, 0.64)
    ax.set_xticks([-0.6, 0.0, 0.6])
    ax.set_yticks(base_y)
    if show_y_labels:
        ax.set_yticklabels([PREDICTOR_LABELS[item] for item in PREDICTORS])
        ax.tick_params(axis="y", length=0, pad=7)
    else:
        ax.tick_params(axis="y", length=0, labelleft=False)
    ax.set_ylim(-0.55, len(PREDICTORS) - 0.45)
    ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    style_frame(ax)
    ax.set_title(
        COEFFICIENT_TITLES[outcome],
        fontsize=10.3,
        fontweight="normal",
        color=INK,
        pad=8,
    )


def transform_values(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        return values
    if transform == "log1p":
        return np.log1p(np.clip(values, 0.0, None))
    raise ValueError(f"Unknown transform: {transform}")


def relative_point_density(x: np.ndarray, y: np.ndarray, bins: int = 46) -> np.ndarray:
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins)
    x_index = np.clip(np.searchsorted(x_edges, x, side="right") - 1, 0, bins - 1)
    y_index = np.clip(np.searchsorted(y_edges, y, side="right") - 1, 0, bins - 1)
    density = np.log1p(counts[x_index, y_index])
    maximum = float(density.max())
    return density / maximum if maximum > 0 else np.zeros_like(density)


def draw_validation(
    ax: plt.Axes,
    outcome: str,
    oof: pd.DataFrame,
    r_squared: float,
) -> None:
    spec = VALIDATION[outcome]
    observed_raw = oof[spec["observed"]].to_numpy(dtype=float)
    predicted_raw = oof[spec["predicted"]].to_numpy(dtype=float)
    transform = str(spec["transform"])
    observed = transform_values(observed_raw, transform)
    predicted = transform_values(predicted_raw, transform)

    density = relative_point_density(predicted, observed)
    order = np.argsort(density, kind="stable")
    ax.scatter(
        predicted[order],
        observed[order],
        c=density[order],
        cmap=DENSITY_CMAP,
        vmin=0.0,
        vmax=1.0,
        s=7.5,
        alpha=0.56,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )

    raw_limits = tuple(float(value) for value in spec["limits"])
    plot_limits = transform_values(np.asarray(raw_limits), transform)
    ax.plot(
        plot_limits,
        plot_limits,
        color=ONE_TO_ONE,
        linewidth=1.15,
        linestyle=(0, (4, 3)),
        zorder=3,
    )

    fitted = lowess(
        observed,
        predicted,
        frac=float(spec["frac"]),
        it=1,
        delta=max(0.0, 0.01 * float(np.ptp(predicted))),
        return_sorted=True,
    )
    ax.plot(fitted[:, 0], fitted[:, 1], color=FIT, linewidth=2.05, zorder=4)

    ticks_raw = np.asarray(spec["ticks"], dtype=float)
    ticks_plot = transform_values(ticks_raw, transform)
    ax.set_xlim(plot_limits)
    ax.set_ylim(plot_limits)
    ax.set_xticks(ticks_plot, [f"{value:g}" for value in ticks_raw])
    ax.set_yticks(ticks_plot, [f"{value:g}" for value in ticks_raw])
    ax.set_xlabel(str(spec["x_label"]), labelpad=5)
    ax.set_ylabel(str(spec["y_label"]), labelpad=5)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color=GRID, linewidth=0.55, zorder=0)
    style_frame(ax)
    ax.text(
        0.055,
        0.94,
        rf"OOF $R^2$ = {r_squared:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
        zorder=6,
    )


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sem, performance, oof = load_data()
    performance = performance.set_index("outcome").loc[OUTCOMES]

    fig = plt.figure(figsize=(7.75, 7.45), facecolor="white")
    coefficient_axes = [
        fig.add_axes([0.29, 0.64, 0.195, 0.285]),
        fig.add_axes([0.525, 0.64, 0.195, 0.285]),
        fig.add_axes([0.76, 0.64, 0.195, 0.285]),
    ]
    validation_axes = [
        fig.add_axes([0.07, 0.18, 0.25, 0.28]),
        fig.add_axes([0.375, 0.18, 0.25, 0.28]),
        fig.add_axes([0.68, 0.18, 0.25, 0.28]),
    ]

    for index, (ax, outcome) in enumerate(zip(coefficient_axes, OUTCOMES)):
        draw_coefficient_model(
            ax,
            sem,
            outcome,
            show_y_labels=index == 0,
        )
    for ax, outcome in zip(validation_axes, OUTCOMES):
        draw_validation(
            ax,
            outcome,
            oof,
            float(performance.loc[outcome, "oof_cell_r2"]),
        )

    fig.text(0.028, 0.935, "A", fontsize=16.5, fontweight="bold", color=INK)
    for x_position, letter in zip([0.04, 0.345, 0.65], ["B", "C", "D"]):
        fig.text(x_position, 0.48, letter, fontsize=16.5, fontweight="bold", color=INK)

    fig.text(
        0.63,
        0.59,
        "Standardised spatial-error coefficient (95% CI)",
        ha="center",
        va="center",
        fontsize=10.5,
        color=TEXT,
    )

    calibration_legend = [
        Line2D(
            [0],
            [0],
            color=ONE_TO_ONE,
            linewidth=1.3,
            linestyle=(0, (4, 3)),
            label="1:1",
        ),
        Line2D([0], [0], color=FIT, linewidth=2.1, label="LOWESS"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#245A82",
            markeredgecolor="none",
            markersize=6.2,
            label="Point density",
        ),
    ]
    fig.legend(
        handles=calibration_legend,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=3,
        fontsize=10.0,
        handlelength=2.1,
        handletextpad=0.55,
        columnspacing=1.6,
    )

    png_path = FIGURE_STEM.with_suffix(".png")
    pdf_path = FIGURE_STEM.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(LATEX_IMAGE_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[32] wrote {png_path}")
    print(f"[32] wrote {pdf_path}")
    print(f"[32] wrote {LATEX_IMAGE_PATH}")


if __name__ == "__main__":
    main()
