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
from matplotlib.lines import Line2D


LONDON = ROOT / "london"
MODEL_DIR = LONDON / "outputs" / "tables" / "nine_domain_models"
PERFORMANCE_PATH = MODEL_DIR / "model_performance.csv"
FIGURE_DIR = LONDON / "outputs" / "figures" / "multidomain"
FIGURE_STEM = FIGURE_DIR / "fig_04_03_02_model_specification_performance"

TEXT = "#454846"
MUTED = "#747A77"
GRID = "#E1E4E2"
FRAME = "#454A48"
CORE = "#6D7471"
SINGLE = "#397B9D"
FULL = "#D66A4A"

MODEL_ORDER = [
    "form_core",
    "form_plus_functional_mix",
    "form_plus_town_centre",
    "form_plus_income",
    "form_context_full",
]
MODEL_LABELS = {
    "form_core": "Core morphology",
    "form_plus_functional_mix": "+ functional diversity",
    "form_plus_town_centre": "+ town-centre distance",
    "form_plus_income": "+ income deprivation",
    "form_context_full": "Full context model",
}
OUTCOMES = ["domain_count", "mean_time", "facility_count"]
OUTCOME_LABELS = {
    "domain_count": "Domains reached",
    "mean_time": "Mean walking time",
    "facility_count": "Reachable facilities",
}
MARKERS = {
    "form_core": "o",
    "form_plus_functional_mix": "o",
    "form_plus_town_centre": "o",
    "form_plus_income": "o",
    "form_context_full": "D",
}
COLORS = {
    "form_core": CORE,
    "form_plus_functional_mix": SINGLE,
    "form_plus_town_centre": SINGLE,
    "form_plus_income": SINGLE,
    "form_context_full": FULL,
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.6,
            "axes.titlesize": 9.3,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "axes.edgecolor": FRAME,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_performance() -> pd.DataFrame:
    data = pd.read_csv(PERFORMANCE_PATH)
    required = {"model", "outcome", "oof_cell_r2"}
    missing = required.difference(data.columns)
    if missing:
        raise RuntimeError(f"Missing model-performance columns: {sorted(missing)}")
    subset = data.loc[
        data["model"].isin(MODEL_ORDER) & data["outcome"].isin(OUTCOMES),
        ["model", "outcome", "oof_cell_r2"],
    ].copy()
    if len(subset) != len(MODEL_ORDER) * len(OUTCOMES):
        raise RuntimeError("Expected five model specifications for each of three outcomes")
    if subset.duplicated(["model", "outcome"]).any():
        raise RuntimeError("Duplicate model-outcome performance rows")
    return subset


def plot_outcome(
    ax: plt.Axes,
    data: pd.DataFrame,
    outcome: str,
    show_labels: bool,
) -> None:
    outcome_data = data.loc[data["outcome"].eq(outcome)].set_index("model")
    values = outcome_data.loc[MODEL_ORDER, "oof_cell_r2"].astype(float)
    y = np.arange(len(MODEL_ORDER))[::-1]
    core_value = float(values.loc["form_core"])

    ax.axvline(core_value, color=CORE, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    for y_value, model in zip(y, MODEL_ORDER, strict=True):
        value = float(values.loc[model])
        if model != "form_core":
            ax.plot(
                [core_value, value],
                [y_value, y_value],
                color=GRID,
                linewidth=1.4,
                solid_capstyle="round",
                zorder=2,
            )
        ax.scatter(
            [value],
            [y_value],
            s=30 if model != "form_context_full" else 34,
            marker=MARKERS[model],
            color=COLORS[model],
            edgecolor="white",
            linewidth=0.55,
            zorder=3,
        )
        offset = 0.003 if value <= 0.828 else -0.003
        ha = "left" if offset > 0 else "right"
        ax.text(
            value + offset,
            y_value,
            f"{value:.3f}",
            ha=ha,
            va="center",
            fontsize=7.0,
            color=TEXT,
            zorder=4,
        )

    ax.set_xlim(0.695, 0.845)
    ax.set_xticks([0.70, 0.75, 0.80, 0.85])
    ax.set_ylim(-0.65, len(MODEL_ORDER) - 0.35)
    ax.set_yticks(y)
    if show_labels:
        ax.set_yticklabels([MODEL_LABELS[model] for model in MODEL_ORDER])
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.text(
        0.0,
        1.055,
        OUTCOME_LABELS[outcome],
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.3,
        fontweight="normal",
        color=TEXT,
    )


def main() -> None:
    configure_style()
    performance = load_performance()
    fig, axes = plt.subplots(1, 3, figsize=(6.10, 3.45), sharey=False)
    for index, (ax, outcome) in enumerate(zip(axes, OUTCOMES, strict=True)):
        plot_outcome(ax, performance, outcome, index == 0)

    legend = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=CORE, markeredgecolor="white", label="Core model"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=SINGLE, markeredgecolor="white", label="Single-context extension"),
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=FULL, markeredgecolor="white", label="Full context model"),
    ]
    fig.text(
        0.62,
        0.145,
        r"Pooled spatial-block OOF $R^2$",
        ha="center",
        va="center",
        fontsize=8.8,
        color=TEXT,
    )
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.014),
        ncol=3,
        frameon=False,
        fontsize=7.5,
        columnspacing=1.5,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.255, right=0.988, top=0.89, bottom=0.245, wspace=0.16)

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
