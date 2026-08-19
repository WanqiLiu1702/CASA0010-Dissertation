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
from libpysal.weights import W
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from spreg import GM_Error_Het


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"
DOCS = LONDON / "docs"

MORPH_PATH = PROCESSED / "morphology" / "square_500m_morphology_base_london.gpkg"
MORPH_LAYER = "square_500m_morphology_base"
ACCESS_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
ACCESS_LAYER = "square_500m_nine_domain_accessibility"
DEPTH_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_opportunity_depth_london.gpkg"
)
DEPTH_LAYER = "square_500m_nine_domain_opportunity_depth"
FOLD_PATH = PROCESSED / "morphology" / "square_500m_spatial_cv_folds_london.gpkg"
FOLD_LAYER = "square_500m_spatial_cv_folds"

MODEL_DIR = OUTPUTS / "tables" / "nine_domain_models"
PREDICTION_GPKG = (
    PROCESSED / "morphology" / "square_500m_nine_domain_model_predictions_london.gpkg"
)
PREDICTION_LAYER = "square_500m_nine_domain_model_predictions"
REPORT_PATH = DOCS / "nine_domain_morphology_model_results.md"
METADATA_PATH = OUTPUTS / "metadata" / "nine_domain_morphology_models.json"

RANDOM_SEED = 42
N_FOLDS = 5
N_PERMUTATIONS = 999

FORM_CORE = [
    "population_density_log1p",
    "building_coverage_ratio",
    "mean_street_segment_length_log1p",
    "local_network_reach_800m_log1p",
]

MODEL_SPECS = {
    "form_core": FORM_CORE,
    "form_plus_functional_mix": [*FORM_CORE, "poi_context_diversity_shannon"],
    "form_plus_town_centre": [
        *FORM_CORE,
        "distance_to_nearest_town_centre_log1p",
    ],
    "form_plus_income": [*FORM_CORE, "income_deprivation_score_2025"],
    "form_context_full": [
        *FORM_CORE,
        "poi_context_diversity_shannon",
        "distance_to_nearest_town_centre_log1p",
        "income_deprivation_score_2025",
    ],
}

PREDICTOR_LABELS = {
    "population_density_log1p": "Population density (log)",
    "building_coverage_ratio": "Building coverage ratio",
    "mean_street_segment_length_log1p": "Topological segment length (log)",
    "local_network_reach_800m_log1p": "Local network reach, 800 m (log)",
    "poi_context_diversity_shannon": "POI functional diversity (Shannon)",
    "distance_to_nearest_town_centre_log1p": (
        "Distance to nearest town centre (log)"
    ),
    "income_deprivation_score_2025": "Income deprivation score (2025)",
}

OUTCOMES = {
    "domain_count": {
        "source": "domains_15min_count",
        "model": "domains_15min_count",
        "label": "Domains reachable within 15 minutes",
        "family": "binomial_9_trials",
        "unit": "domains",
        "residual_direction": "prediction_minus_observation",
    },
    "mean_time": {
        "source": "equal_domain_mean_time_min",
        "model": "log_equal_domain_mean_time_min",
        "label": "Equal-domain mean walking time",
        "family": "gamma_log",
        "unit": "minutes",
        "residual_direction": "observation_minus_prediction",
    },
    "facility_count": {
        "source": "total_distinct_domain_facilities_15min",
        "model": "log1p_total_distinct_domain_facilities_15min",
        "label": "Distinct facilities reachable within 15 minutes",
        "family": "negative_binomial_log",
        "unit": "facilities",
        "residual_direction": "prediction_minus_observation",
    },
}


def log(message: str) -> None:
    print(f"[31] {message}", flush=True)


def load_or_create_spatial_folds(
    morph: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if FOLD_PATH.exists():
        return gpd.read_file(FOLD_PATH, layer=FOLD_LAYER)
    points = morph.geometry.representative_point()
    coordinates = np.column_stack([points.x.to_numpy(), points.y.to_numpy()])
    scaled = StandardScaler().fit_transform(coordinates)
    fold_ids = KMeans(
        n_clusters=N_FOLDS,
        random_state=RANDOM_SEED,
        n_init=50,
    ).fit_predict(scaled)
    folds = morph[["cell_id", "geometry"]].copy()
    folds["spatial_cv_fold"] = fold_ids
    FOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    folds.to_file(FOLD_PATH, layer=FOLD_LAYER, driver="GPKG")
    return folds


def load_data() -> gpd.GeoDataFrame:
    morph = gpd.read_file(MORPH_PATH, layer=MORPH_LAYER).reset_index(drop=True)
    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER)
    depth = gpd.read_file(DEPTH_PATH, layer=DEPTH_LAYER)
    folds = load_or_create_spatial_folds(morph)

    for name, frame in (
        ("morphology", morph),
        ("accessibility", access),
        ("facility choice", depth),
        ("spatial folds", folds),
    ):
        if len(frame) != 6672 or frame["cell_id"].nunique() != 6672:
            raise RuntimeError(f"Unexpected {name} cell coverage")

    access_columns = [
        "cell_id",
        "domains_15min_count",
        "equal_domain_mean_time_min",
    ]
    depth_columns = ["cell_id", "total_distinct_domain_facilities_15min"]
    fold_columns = ["cell_id", "spatial_cv_fold"]
    data = morph.merge(
        access[access_columns], on="cell_id", how="left", validate="one_to_one"
    )
    data = data.merge(
        depth[depth_columns], on="cell_id", how="left", validate="one_to_one"
    )
    data = data.merge(
        folds[fold_columns], on="cell_id", how="left", validate="one_to_one"
    )
    data["log_equal_domain_mean_time_min"] = np.log(
        data["equal_domain_mean_time_min"]
    )
    data["log1p_total_distinct_domain_facilities_15min"] = np.log1p(
        data["total_distinct_domain_facilities_15min"]
    )

    required = {
        "cell_id",
        "population_2024",
        "geometry",
        "spatial_cv_fold",
        *{column for columns in MODEL_SPECS.values() for column in columns},
        *{settings["source"] for settings in OUTCOMES.values()},
        *{settings["model"] for settings in OUTCOMES.values()},
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise RuntimeError(f"Missing model columns: {missing}")
    if data[list(required.difference({"geometry"}))].isna().any().any():
        raise RuntimeError("Model table contains missing values")
    if sorted(data["spatial_cv_fold"].unique().tolist()) != list(range(N_FOLDS)):
        raise RuntimeError("Unexpected spatial fold identifiers")
    return gpd.GeoDataFrame(data, geometry="geometry", crs=morph.crs)


def build_weights(data: gpd.GeoDataFrame) -> W:
    left = data[["cell_id", "geometry"]]
    joined = gpd.sjoin(
        left,
        left,
        how="inner",
        predicate="touches",
        lsuffix="left",
        rsuffix="right",
    )
    joined = joined.loc[joined["cell_id_left"].ne(joined["cell_id_right"])]
    lookup = pd.Series(np.arange(len(data)), index=data["cell_id"])
    left_index = joined["cell_id_left"].map(lookup).to_numpy(dtype=int)
    right_index = joined["cell_id_right"].map(lookup).to_numpy(dtype=int)
    neighbours = {index: set() for index in range(len(data))}
    for source, destination in zip(left_index, right_index):
        neighbours[int(source)].add(int(destination))
    weights = W(
        {key: sorted(value) for key, value in neighbours.items()},
        silence_warnings=True,
    )
    weights.transform = "r"
    return weights


def calculate_vif(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec, predictors in MODEL_SPECS.items():
        x = StandardScaler().fit_transform(data[predictors].to_numpy(dtype=float))
        for index, predictor in enumerate(predictors):
            target = x[:, index]
            others = np.delete(x, index, axis=1)
            r2 = LinearRegression().fit(others, target).score(others, target)
            rows.append(
                {
                    "model": spec,
                    "predictor": predictor,
                    "label": PREDICTOR_LABELS[predictor],
                    "vif": np.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2),
                }
            )
    return pd.DataFrame(rows)


def nb_alpha(values: np.ndarray) -> float:
    mean = float(np.mean(values))
    variance = float(np.var(values, ddof=1))
    if mean <= 0:
        return 1.0
    return float(np.clip((variance - mean) / (mean * mean), 1e-6, 10.0))


def fit_outcome_model(
    x: np.ndarray,
    y: np.ndarray,
    outcome: str,
    robust: bool,
):
    design = sm.add_constant(x, has_constant="add")
    fit_kwargs = {"cov_type": "HC3"} if robust else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if outcome == "domain_count":
            model = sm.GLM(
                y / 9.0,
                design,
                family=sm.families.Binomial(),
                freq_weights=np.full(len(y), 9.0),
            ).fit(**fit_kwargs)
        elif outcome == "mean_time":
            model = sm.GLM(
                y,
                design,
                family=sm.families.Gamma(link=sm.families.links.Log()),
            ).fit(**fit_kwargs)
        elif outcome == "facility_count":
            model = sm.GLM(
                y,
                design,
                family=sm.families.NegativeBinomial(
                    alpha=nb_alpha(y), link=sm.families.links.Log()
                ),
            ).fit(**fit_kwargs)
        else:
            raise KeyError(outcome)
    return model


def model_prediction(model, design: np.ndarray, outcome: str) -> np.ndarray:
    prediction = np.asarray(model.predict(sm.add_constant(design, has_constant="add")))
    if outcome == "domain_count":
        prediction = prediction * 9.0
        return np.clip(prediction, 0.0, 9.0)
    if outcome == "mean_time":
        return np.clip(prediction, 0.0, 60.0)
    return np.clip(prediction, 0.0, None)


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


def full_glm(
    data: pd.DataFrame,
    predictors: list[str],
    spec: str,
    outcome: str,
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    scaler = StandardScaler()
    x = scaler.fit_transform(data[predictors].to_numpy(dtype=float))
    y = data[OUTCOMES[outcome]["source"]].to_numpy(dtype=float)
    model = fit_outcome_model(x, y, outcome, robust=True)
    fitted = model_prediction(model, x, outcome)
    names = ["Intercept", *predictors]
    coefficient_rows = []
    confidence = np.asarray(model.conf_int())
    for index, term in enumerate(names):
        coefficient = float(model.params[index])
        if outcome == "domain_count":
            transformed_effect = float(np.exp(coefficient))
            transformed_effect_label = "odds_ratio_per_sd"
        else:
            transformed_effect = float((np.exp(coefficient) - 1.0) * 100.0)
            transformed_effect_label = "percent_change_per_sd"
        coefficient_rows.append(
            {
                "model": spec,
                "outcome": outcome,
                "family": OUTCOMES[outcome]["family"],
                "term": term,
                "label": "Intercept" if term == "Intercept" else PREDICTOR_LABELS[term],
                "coefficient": coefficient,
                "robust_std_error": float(model.bse[index]),
                "p_value": float(model.pvalues[index]),
                "ci_low": float(confidence[index, 0]),
                "ci_high": float(confidence[index, 1]),
                "effect_scale": transformed_effect_label,
                "transformed_effect": transformed_effect,
            }
        )
    model_metrics = metrics(y, fitted)
    model_metrics.update(
        {
            "aic": float(model.aic),
            "deviance": float(model.deviance),
            "nb_alpha": nb_alpha(y) if outcome == "facility_count" else np.nan,
        }
    )
    return pd.DataFrame(coefficient_rows), model_metrics, fitted


def spatial_cross_validation(
    data: pd.DataFrame,
    predictors: list[str],
    spec: str,
    outcome: str,
) -> tuple[pd.DataFrame, dict[str, float], np.ndarray]:
    raw_x = data[predictors].to_numpy(dtype=float)
    y = data[OUTCOMES[outcome]["source"]].to_numpy(dtype=float)
    population = data["population_2024"].to_numpy(dtype=float)
    groups = data["spatial_cv_fold"].to_numpy(dtype=int)
    splitter = GroupKFold(n_splits=N_FOLDS)
    oof_prediction = np.full(len(data), np.nan)
    rows = []
    for fold, (train, test) in enumerate(splitter.split(raw_x, y, groups), start=1):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(raw_x[train])
        x_test = scaler.transform(raw_x[test])
        model = fit_outcome_model(x_train, y[train], outcome, robust=False)
        prediction = model_prediction(model, x_test, outcome)
        oof_prediction[test] = prediction
        cell_metrics = metrics(y[test], prediction)
        population_metrics = metrics(y[test], prediction, weights=population[test])
        rows.append(
            {
                "model": spec,
                "outcome": outcome,
                "fold": fold,
                "test_group": int(np.unique(groups[test])[0]),
                "test_n": int(len(test)),
                "cell_r2": cell_metrics["r2"],
                "cell_rmse": cell_metrics["rmse"],
                "cell_mae": cell_metrics["mae"],
                "population_r2": population_metrics["r2"],
                "population_rmse": population_metrics["rmse"],
                "population_mae": population_metrics["mae"],
            }
        )
    if not np.isfinite(oof_prediction).all():
        raise RuntimeError(f"Incomplete OOF predictions for {spec}, {outcome}")
    pooled_cell = metrics(y, oof_prediction)
    pooled_population = metrics(y, oof_prediction, weights=population)
    fold_results = pd.DataFrame(rows)
    summary = {
        "spatial_cv_cell_r2_mean": float(fold_results["cell_r2"].mean()),
        "spatial_cv_cell_r2_min": float(fold_results["cell_r2"].min()),
        "spatial_cv_cell_rmse_mean": float(fold_results["cell_rmse"].mean()),
        "spatial_cv_cell_mae_mean": float(fold_results["cell_mae"].mean()),
        "spatial_cv_population_r2_mean": float(
            fold_results["population_r2"].mean()
        ),
        "spatial_cv_population_rmse_mean": float(
            fold_results["population_rmse"].mean()
        ),
        "spatial_cv_population_mae_mean": float(
            fold_results["population_mae"].mean()
        ),
        "oof_cell_r2": pooled_cell["r2"],
        "oof_cell_rmse": pooled_cell["rmse"],
        "oof_cell_mae": pooled_cell["mae"],
        "oof_population_r2": pooled_population["r2"],
        "oof_population_rmse": pooled_population["rmse"],
        "oof_population_mae": pooled_population["mae"],
    }
    return fold_results, summary, oof_prediction


def moran_result(values: np.ndarray, weights: W, label: str, outcome: str) -> dict:
    values = np.asarray(values, dtype=float)
    centred = values - float(np.mean(values))
    denominator = float(np.dot(centred, centred))
    if denominator <= 0:
        observed = np.nan
        simulated = np.full(N_PERMUTATIONS, np.nan)
    else:
        observed = float(
            len(values)
            / weights.s0
            * np.dot(centred, weights.sparse @ centred)
            / denominator
        )
        rng = np.random.default_rng(RANDOM_SEED)
        simulated = np.empty(N_PERMUTATIONS, dtype=float)
        for index in range(N_PERMUTATIONS):
            permuted = rng.permutation(centred)
            simulated[index] = float(
                len(values)
                / weights.s0
                * np.dot(permuted, weights.sparse @ permuted)
                / denominator
            )
    expected = -1.0 / (len(values) - 1)
    p_value = float(
        (1 + np.sum(np.abs(simulated - expected) >= abs(observed - expected)))
        / (N_PERMUTATIONS + 1)
    )
    z_sim = float((observed - np.mean(simulated)) / np.std(simulated, ddof=1))
    return {
        "outcome": outcome,
        "residual_type": label,
        "moran_i": observed,
        "p_value_permutation": p_value,
        "z_sim": z_sim,
        "permutations": N_PERMUTATIONS,
    }


def spatial_error_model(
    data: gpd.GeoDataFrame,
    weights: W,
    outcome: str,
) -> tuple[pd.DataFrame, dict[str, float], list[dict]]:
    predictors = FORM_CORE
    x = StandardScaler().fit_transform(data[predictors].to_numpy(dtype=float))
    raw_y = data[OUTCOMES[outcome]["model"]].to_numpy(dtype=float)
    y = StandardScaler().fit_transform(raw_y.reshape(-1, 1))
    model = GM_Error_Het(
        y,
        x,
        w=weights,
        name_y=OUTCOMES[outcome]["model"],
        name_x=predictors,
        name_w="queen_contiguity",
        name_ds="Greater London 500m grid",
    )
    names = ["Intercept", *predictors, "lambda"]
    rows = []
    for index, term in enumerate(names):
        z_value, p_value = model.z_stat[index]
        coefficient = float(model.betas[index, 0])
        standard_error = float(model.std_err[index])
        rows.append(
            {
                "model": "form_core_spatial_error",
                "outcome": outcome,
                "modelled_outcome": OUTCOMES[outcome]["model"],
                "term": term,
                "label": (
                    "Spatial error lambda"
                    if term == "lambda"
                    else "Intercept"
                    if term == "Intercept"
                    else PREDICTOR_LABELS[term]
                ),
                "coefficient_sd": coefficient,
                "std_error": standard_error,
                "z_value": float(z_value),
                "p_value": float(p_value),
                "ci_low": coefficient - 1.96 * standard_error,
                "ci_high": coefficient + 1.96 * standard_error,
            }
        )
    residual_rows = [
        moran_result(raw_y, weights, "raw_modelled_outcome", outcome),
        moran_result(model.u.ravel(), weights, "spatial_error_raw_residual", outcome),
        moran_result(
            model.e_filtered.ravel(),
            weights,
            "spatial_error_filtered_residual",
            outcome,
        ),
    ]
    summary = {
        "spatial_error_pseudo_r2": float(model.pr2),
        "spatial_error_lambda": float(model.betas[-1, 0]),
        "spatial_error_raw_residual_moran_i": residual_rows[1]["moran_i"],
        "spatial_error_filtered_residual_moran_i": residual_rows[2]["moran_i"],
        "spatial_error_filtered_residual_moran_p": residual_rows[2][
            "p_value_permutation"
        ],
    }
    return pd.DataFrame(rows), summary, residual_rows


def deficit_residual(
    observed: np.ndarray, predicted: np.ndarray, outcome: str
) -> np.ndarray:
    if OUTCOMES[outcome]["residual_direction"] == "observation_minus_prediction":
        return observed - predicted
    return predicted - observed


def write_report(performance: pd.DataFrame, sem: pd.DataFrame) -> None:
    core = performance.loc[performance["model"].eq("form_core")].set_index("outcome")
    terms = sem.loc[
        sem["term"].isin(FORM_CORE)
    ].copy()
    with REPORT_PATH.open("w", encoding="utf-8") as stream:
        stream.write("# Nine-domain accessibility and urban morphology models\n\n")
        stream.write(
            "All models use 6,672 Greater London 500 m grid cells. Core predictors "
            "are log population density, building coverage ratio, log mean "
            "topological street-segment length and log 800 m local walking-network "
            "reach. Coefficients are associations, not causal effects.\n\n"
        )
        stream.write("## Core-model spatial prediction\n\n")
        stream.write(
            "| Outcome | In-sample R2 | OOF spatial R2 | OOF RMSE | OOF MAE | "
            "Population-weighted OOF R2 |\n"
        )
        stream.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for outcome, settings in OUTCOMES.items():
            row = core.loc[outcome]
            stream.write(
                f"| {settings['label']} | {row['in_sample_r2']:.3f} | "
                f"{row['oof_cell_r2']:.3f} | {row['oof_cell_rmse']:.3f} | "
                f"{row['oof_cell_mae']:.3f} | {row['oof_population_r2']:.3f} |\n"
            )
        stream.write("\n## Core spatial-error coefficients\n\n")
        stream.write(
            "Both predictors and the modelled outcome are standardised. Mean time "
            "is modelled on the log scale and facility count on the log1p scale.\n\n"
        )
        stream.write(
            "| Outcome | Predictor | Coefficient | 95% CI | p |\n"
            "| --- | --- | ---: | ---: | ---: |\n"
        )
        for _, row in terms.iterrows():
            stream.write(
                f"| {OUTCOMES[row['outcome']]['label']} | {row['label']} | "
                f"{row['coefficient_sd']:.3f} | {row['ci_low']:.3f} to "
                f"{row['ci_high']:.3f} | {row['p_value']:.3g} |\n"
            )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTION_GPKG.parent.mkdir(parents=True, exist_ok=True)
    log("loading and merging nine-domain outcomes with morphology inputs")
    data = load_data()
    log("building Queen-contiguity weights")
    weights = build_weights(data)
    vif = calculate_vif(data)

    coefficient_frames = []
    fold_frames = []
    performance_rows = []
    sem_frames = []
    residual_rows = []
    prediction_columns: dict[str, np.ndarray] = {}

    for outcome in OUTCOMES:
        log(f"estimating {outcome} models")
        for spec, predictors in MODEL_SPECS.items():
            coefficients, in_sample, _ = full_glm(data, predictors, spec, outcome)
            folds, cv, oof = spatial_cross_validation(
                data, predictors, spec, outcome
            )
            coefficient_frames.append(coefficients)
            fold_frames.append(folds)
            performance_rows.append(
                {
                    "model": spec,
                    "outcome": outcome,
                    "label": OUTCOMES[outcome]["label"],
                    "family": OUTCOMES[outcome]["family"],
                    "in_sample_r2": in_sample["r2"],
                    "in_sample_rmse": in_sample["rmse"],
                    "in_sample_mae": in_sample["mae"],
                    "aic": in_sample["aic"],
                    "deviance": in_sample["deviance"],
                    "nb_alpha": in_sample["nb_alpha"],
                    **cv,
                }
            )
            if spec == "form_core":
                observed = data[OUTCOMES[outcome]["source"]].to_numpy(dtype=float)
                prediction_columns[f"oof_pred_{outcome}"] = oof
                prediction_columns[f"deficit_resid_{outcome}"] = deficit_residual(
                    observed, oof, outcome
                )
                residual_rows.append(
                    moran_result(
                        prediction_columns[f"deficit_resid_{outcome}"],
                        weights,
                        "spatial_cv_deficit_residual",
                        outcome,
                    )
                )

        sem_coefficients, sem_summary, sem_residuals = spatial_error_model(
            data, weights, outcome
        )
        sem_frames.append(sem_coefficients)
        residual_rows.extend(sem_residuals)
        for row in performance_rows:
            if row["model"] == "form_core" and row["outcome"] == outcome:
                row.update(sem_summary)

    glm_coefficients = pd.concat(coefficient_frames, ignore_index=True)
    fold_metrics = pd.concat(fold_frames, ignore_index=True)
    performance = pd.DataFrame(performance_rows)
    sem_coefficients = pd.concat(sem_frames, ignore_index=True)
    residual_diagnostics = pd.DataFrame(residual_rows)

    output = data[
        [
            "cell_id",
            "population_2024",
            "spatial_cv_fold",
            *FORM_CORE,
            *[settings["source"] for settings in OUTCOMES.values()],
            "geometry",
        ]
    ].copy()
    for column, values in prediction_columns.items():
        output[column] = values
    if PREDICTION_GPKG.exists():
        PREDICTION_GPKG.unlink()
    output.to_file(PREDICTION_GPKG, layer=PREDICTION_LAYER, driver="GPKG")

    glm_coefficients.to_csv(MODEL_DIR / "glm_coefficients.csv", index=False)
    sem_coefficients.to_csv(MODEL_DIR / "spatial_error_coefficients.csv", index=False)
    performance.to_csv(MODEL_DIR / "model_performance.csv", index=False)
    fold_metrics.to_csv(MODEL_DIR / "spatial_cv_fold_metrics.csv", index=False)
    residual_diagnostics.to_csv(
        MODEL_DIR / "residual_spatial_diagnostics.csv", index=False
    )
    vif.to_csv(MODEL_DIR / "vif.csv", index=False)
    output.drop(columns="geometry").to_csv(MODEL_DIR / "oof_predictions.csv", index=False)
    section_summary = performance.loc[
        performance["model"].eq("form_core"),
        [
            "outcome",
            "label",
            "family",
            "in_sample_r2",
            "oof_cell_r2",
            "oof_cell_rmse",
            "oof_cell_mae",
            "oof_population_r2",
            "spatial_error_lambda",
            "spatial_error_filtered_residual_moran_i",
            "spatial_error_filtered_residual_moran_p",
        ],
    ].copy()
    section_summary.to_csv(
        MODEL_DIR / "section_4_3_model_summary.csv", index=False
    )
    write_report(performance, sem_coefficients)

    metadata = {
        "generated_by": "london/scripts/31_model_nine_domain_morphology.py",
        "grid_cells": int(len(data)),
        "spatial_cv_folds": N_FOLDS,
        "spatial_weights": "Queen contiguity, row-standardised",
        "moran_permutations": N_PERMUTATIONS,
        "core_predictors": FORM_CORE,
        "model_specs": MODEL_SPECS,
        "outcomes": OUTCOMES,
        "prediction_file": str(PREDICTION_GPKG.relative_to(ROOT)),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"wrote model tables to {MODEL_DIR}")
    log(f"wrote predictions to {PREDICTION_GPKG}")
    log(f"wrote report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
