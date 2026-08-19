from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

MORPH_PATH = PROCESSED / "morphology" / "square_500m_morphology_base_london.gpkg"
ACCESS_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
FOLD_PATH = PROCESSED / "morphology" / "square_500m_spatial_cv_folds_london.gpkg"
BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"

TABLE_DIR = OUTPUTS / "tables" / "nine_domain_models"
METADATA_PATH = OUTPUTS / "metadata" / "domain_residual_configurations.json"

FORM_CORE = [
    "population_density_log1p",
    "building_coverage_ratio",
    "mean_street_segment_length_log1p",
    "local_network_reach_800m_log1p",
]

DOMAINS = {
    "shopping_supply": {
        "label": "Shopping and supply",
        "short": "Shopping",
        "source": "domain_shopping_supply_mean_time_min",
    },
    "dining_social": {
        "label": "Food and dining",
        "short": "Dining",
        "source": "domain_dining_social_mean_time_min",
    },
    "basic_healthcare": {
        "label": "Basic healthcare",
        "short": "Healthcare",
        "source": "domain_basic_healthcare_mean_time_min",
    },
    "education_learning": {
        "label": "Education and learning",
        "short": "Education",
        "source": "domain_education_learning_mean_time_min",
    },
    "green_public_space": {
        "label": "Green public space",
        "short": "Green space",
        "source": "domain_green_public_space_mean_time_min",
    },
    "sports_recreation": {
        "label": "Sports and recreation",
        "short": "Sports",
        "source": "domain_sports_recreation_mean_time_min",
    },
    "culture_community": {
        "label": "Culture and community",
        "short": "Culture",
        "source": "domain_culture_community_mean_time_min",
    },
    "daily_public_services": {
        "label": "Daily public services",
        "short": "Public services",
        "source": "domain_daily_public_services_mean_time_min",
    },
    "public_transport": {
        "label": "Public transport",
        "short": "Transport",
        "source": "domain_public_transport_mean_time_min",
    },
}

N_FOLDS = 5


def metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    return {
        "r2": float(r2_score(observed, predicted, sample_weight=weights)),
        "rmse": float(
            mean_squared_error(observed, predicted, sample_weight=weights) ** 0.5
        ),
        "mae": float(mean_absolute_error(observed, predicted, sample_weight=weights)),
    }


def load_inputs() -> gpd.GeoDataFrame:
    morphology = gpd.read_file(MORPH_PATH)
    accessibility = gpd.read_file(ACCESS_PATH)
    folds = gpd.read_file(FOLD_PATH)

    for name, frame in {
        "morphology": morphology,
        "accessibility": accessibility,
        "folds": folds,
    }.items():
        if len(frame) != 6672 or frame["cell_id"].nunique() != 6672:
            raise RuntimeError(f"Unexpected {name} grid")

    access_columns = [item["source"] for item in DOMAINS.values()]
    data = morphology[["cell_id", "population_2024", *FORM_CORE, "geometry"]].copy()
    data = data.merge(
        accessibility[["cell_id", *access_columns]],
        on="cell_id",
        how="left",
        validate="one_to_one",
    )
    data = data.merge(
        folds[["cell_id", "spatial_cv_fold"]],
        on="cell_id",
        how="left",
        validate="one_to_one",
    )
    required = [*FORM_CORE, *access_columns, "spatial_cv_fold"]
    if data[required].isna().any().any():
        raise RuntimeError("Missing values in domain residual model inputs")
    return gpd.GeoDataFrame(data, geometry="geometry", crs=morphology.crs)


def domain_oof_predictions(
    data: gpd.GeoDataFrame, domain: str, source: str
) -> tuple[np.ndarray, dict[str, float]]:
    raw_x = data[FORM_CORE].to_numpy(dtype=float)
    y = data[source].to_numpy(dtype=float)
    population = data["population_2024"].to_numpy(dtype=float)
    groups = data["spatial_cv_fold"].to_numpy(dtype=int)
    splitter = GroupKFold(n_splits=N_FOLDS)
    prediction = np.full(len(data), np.nan)

    for train, test in splitter.split(raw_x, y, groups):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(raw_x[train])
        x_test = scaler.transform(raw_x[test])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GLM(
                y[train],
                sm.add_constant(x_train, has_constant="add"),
                family=sm.families.Gamma(link=sm.families.links.Log()),
            ).fit()
        fold_prediction = np.asarray(
            model.predict(sm.add_constant(x_test, has_constant="add")), dtype=float
        )
        prediction[test] = np.clip(fold_prediction, 0.0, 60.0)

    if not np.isfinite(prediction).all():
        raise RuntimeError(f"Incomplete OOF prediction for {domain}")
    cell = metrics(y, prediction)
    population_metrics = metrics(y, prediction, weights=population)
    return prediction, {
        "domain": domain,
        "label": DOMAINS[domain]["label"],
        "family": "gamma_log",
        "n_cells": int(len(data)),
        "oof_r2": cell["r2"],
        "oof_rmse_min": cell["rmse"],
        "oof_mae_min": cell["mae"],
        "population_weighted_oof_r2": population_metrics["r2"],
        "population_weighted_oof_rmse_min": population_metrics["rmse"],
        "population_weighted_oof_mae_min": population_metrics["mae"],
    }


def assign_boroughs(data: gpd.GeoDataFrame) -> pd.Series:
    boroughs = gpd.read_file(BOROUGH_PATH).to_crs(data.crs)
    if len(boroughs) != 33 or boroughs["name"].nunique() != 33:
        raise RuntimeError("Unexpected borough boundary layer")
    points = data[["cell_id", "geometry"]].copy()
    points["geometry"] = points.geometry.representative_point()
    joined = gpd.sjoin(
        points,
        boroughs[["name", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined.drop(columns=["index_right"])
    if joined["cell_id"].duplicated().any() or joined["name"].isna().any():
        raise RuntimeError("Borough assignment did not produce one match per grid cell")
    return data["cell_id"].map(joined.set_index("cell_id")["name"])


def population_weighted_mean(group: pd.DataFrame, column: str) -> float:
    values = group[column].to_numpy(dtype=float)
    weights = group["population_2024"].to_numpy(dtype=float)
    if float(weights.sum()) <= 0:
        return float(np.mean(values))
    return float(np.average(values, weights=weights))


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    performance_rows = []

    for domain, specification in DOMAINS.items():
        observed = data[specification["source"]].to_numpy(dtype=float)
        prediction, performance = domain_oof_predictions(
            data, domain, specification["source"]
        )
        rmse = float(performance["oof_rmse_min"])
        deficit = observed - prediction
        data[f"oof_pred_{domain}_min"] = prediction
        data[f"deficit_{domain}_min"] = deficit
        data[f"deficit_{domain}_rmse"] = deficit / rmse
        performance_rows.append(performance)

    residual_columns = [f"deficit_{domain}_rmse" for domain in DOMAINS]
    if not np.isfinite(data[residual_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite standardized domain residuals")

    correlation = data[residual_columns].corr(method="spearman")
    correlation.index = list(DOMAINS)
    correlation.columns = list(DOMAINS)

    data["borough"] = assign_boroughs(data)
    borough_rows = []
    for borough, group in data.groupby("borough", sort=True):
        for domain in DOMAINS:
            column = f"deficit_{domain}_rmse"
            borough_rows.append(
                {
                    "borough": borough,
                    "domain": domain,
                    "label": DOMAINS[domain]["label"],
                    "population_weighted_mean_deficit_rmse": population_weighted_mean(
                        group, column
                    ),
                    "cell_mean_deficit_rmse": float(group[column].mean()),
                    "n_cells": int(len(group)),
                    "allocated_population": float(group["population_2024"].sum()),
                }
            )
    borough_summary = pd.DataFrame(borough_rows)
    if len(borough_summary) != 33 * 9:
        raise RuntimeError("Unexpected borough-domain residual summary")

    output_columns = [
        "cell_id",
        "population_2024",
        "spatial_cv_fold",
        "borough",
        *[item["source"] for item in DOMAINS.values()],
        *[f"oof_pred_{domain}_min" for domain in DOMAINS],
        *[f"deficit_{domain}_min" for domain in DOMAINS],
        *residual_columns,
    ]
    data.drop(columns="geometry")[output_columns].to_csv(
        TABLE_DIR / "domain_oof_residuals.csv", index=False
    )
    pd.DataFrame(performance_rows).to_csv(
        TABLE_DIR / "domain_residual_model_performance.csv", index=False
    )
    correlation.to_csv(TABLE_DIR / "domain_residual_spearman.csv", index_label="domain")
    borough_summary.to_csv(
        TABLE_DIR / "borough_domain_residuals.csv", index=False
    )

    metadata = {
        "n_cells": int(len(data)),
        "n_boroughs": int(data["borough"].nunique()),
        "n_domains": len(DOMAINS),
        "outcome": "capped within-domain mean walking time in minutes",
        "residual_definition": "observed minus spatial-block OOF prediction",
        "standardisation": "domain residual divided by pooled OOF RMSE",
        "positive_direction": "worse accessibility than predicted",
        "predictors": FORM_CORE,
        "spatial_folds": N_FOLDS,
        "borough_assignment": "grid-cell representative point within borough",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    performance = pd.DataFrame(performance_rows)
    print(performance.to_string(index=False))
    print(f"[34] wrote domain residual outputs to {TABLE_DIR}")


if __name__ == "__main__":
    main()
