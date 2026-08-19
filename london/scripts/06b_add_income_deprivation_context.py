from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import numpy as np
import pandas as pd


LONDON = ROOT / "london"
RAW = LONDON / "raw_data"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"
DOCS = LONDON / "docs"

IMD_PATH = RAW / "deprivation" / "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv"
LSOA_PATH = PROCESSED / "population" / "lsoa_2021_london_population_2024.gpkg"
MORPH_PATH = PROCESSED / "morphology" / "square_500m_morphology_base_london.gpkg"
MORPH_CSV = OUTPUTS / "tables" / "morphology" / "square_500m_morphology_base_london.csv"
CONTEXT_DIR = PROCESSED / "context"
CONTEXT_PATH = CONTEXT_DIR / "square_500m_income_deprivation_2025.gpkg"
CONTEXT_CSV = OUTPUTS / "tables" / "context" / "square_500m_income_deprivation_2025.csv"
REPORT_PATH = DOCS / "income_deprivation_context.md"

LSOA_CODE = "LSOA code (2021)"
INCOME_SCORE = "Income Score (rate)"
INCOME_DECILE = "Income Decile (where 1 is most deprived 10% of LSOAs)"


def log(message: str) -> None:
    print(f"[06b] {message}", flush=True)


def build_grid_context() -> tuple[gpd.GeoDataFrame, dict[str, float]]:
    imd = pd.read_csv(IMD_PATH, usecols=[LSOA_CODE, INCOME_SCORE, INCOME_DECILE])
    imd = imd.rename(
        columns={
            LSOA_CODE: "LSOA21CD",
            INCOME_SCORE: "income_deprivation_score_2025",
            INCOME_DECILE: "income_deprivation_decile_2025",
        }
    )
    lsoa = gpd.read_file(LSOA_PATH)[["LSOA21CD", "population_2024", "geometry"]]
    lsoa = lsoa.merge(imd, on="LSOA21CD", how="left", validate="one_to_one")
    if lsoa["income_deprivation_score_2025"].isna().any():
        missing = int(lsoa["income_deprivation_score_2025"].isna().sum())
        raise ValueError(f"Income deprivation is missing for {missing} London LSOAs")

    morphology = gpd.read_file(MORPH_PATH, layer="square_500m_morphology_base")
    lsoa = lsoa.to_crs(morphology.crs)
    lsoa["lsoa_area_m2"] = lsoa.geometry.area
    lsoa["population_density_m2"] = lsoa["population_2024"] / lsoa["lsoa_area_m2"]

    candidates = gpd.sjoin(
        morphology[["cell_id", "geometry"]],
        lsoa[
            [
                "LSOA21CD",
                "population_density_m2",
                "income_deprivation_score_2025",
                "income_deprivation_decile_2025",
                "geometry",
            ]
        ],
        how="inner",
        predicate="intersects",
    ).reset_index(drop=True)
    lsoa_geometry = lsoa.geometry.iloc[candidates["index_right"].to_numpy()].reset_index(drop=True)
    intersection = candidates.geometry.reset_index(drop=True).intersection(lsoa_geometry)
    candidates["intersection_area_m2"] = intersection.area
    candidates = candidates.loc[candidates["intersection_area_m2"].gt(0)].copy()
    candidates["allocated_population_weight"] = (
        candidates["intersection_area_m2"] * candidates["population_density_m2"]
    )
    candidates["income_weighted"] = (
        candidates["income_deprivation_score_2025"] * candidates["allocated_population_weight"]
    )
    candidates["decile_weighted"] = (
        candidates["income_deprivation_decile_2025"] * candidates["allocated_population_weight"]
    )

    grouped = candidates.groupby("cell_id", as_index=False).agg(
        allocation_weight_check=("allocated_population_weight", "sum"),
        income_weighted=("income_weighted", "sum"),
        decile_weighted=("decile_weighted", "sum"),
        intersecting_lsoa_count=("LSOA21CD", "nunique"),
    )
    grouped["income_deprivation_score_2025"] = (
        grouped["income_weighted"] / grouped["allocation_weight_check"]
    )
    grouped["income_deprivation_decile_2025"] = (
        grouped["decile_weighted"] / grouped["allocation_weight_check"]
    )
    context = morphology[["cell_id", "population_2024", "geometry"]].merge(
        grouped[
            [
                "cell_id",
                "allocation_weight_check",
                "income_deprivation_score_2025",
                "income_deprivation_decile_2025",
                "intersecting_lsoa_count",
            ]
        ],
        on="cell_id",
        how="left",
        validate="one_to_one",
    )
    missing = context["income_deprivation_score_2025"].isna()
    if missing.any():
        if context.loc[missing, "population_2024"].gt(0).any():
            raise ValueError("Income deprivation is missing for populated 500m cells")
        fallback_points = gpd.GeoDataFrame(
            context.loc[missing, ["cell_id"]].copy(),
            geometry=context.loc[missing, "geometry"].representative_point(),
            crs=context.crs,
        )
        nearest = gpd.sjoin_nearest(
            fallback_points,
            lsoa[
                [
                    "income_deprivation_score_2025",
                    "income_deprivation_decile_2025",
                    "geometry",
                ]
            ],
            how="left",
        ).drop_duplicates("cell_id")
        fallback = nearest.set_index("cell_id")
        context_indexed = context.set_index("cell_id")
        context_indexed.loc[fallback.index, "income_deprivation_score_2025"] = fallback[
            "income_deprivation_score_2025"
        ]
        context_indexed.loc[fallback.index, "income_deprivation_decile_2025"] = fallback[
            "income_deprivation_decile_2025"
        ]
        context_indexed.loc[fallback.index, "allocation_weight_check"] = 0.0
        context_indexed.loc[fallback.index, "intersecting_lsoa_count"] = 0
        context = context_indexed.reset_index()

    difference = context["allocation_weight_check"] - context["population_2024"]
    metrics = {
        "cells": len(context),
        "lsoas": len(lsoa),
        "nearest_lsoa_fallback_cells": int(missing.sum()),
        "max_absolute_population_allocation_difference": float(difference.abs().max()),
        "mean_income_deprivation_score": float(context["income_deprivation_score_2025"].mean()),
        "population_weighted_income_deprivation_score": float(
            np.average(
                context["income_deprivation_score_2025"],
                weights=context["population_2024"],
            )
        ),
    }
    return context, metrics


def update_morphology(context: gpd.GeoDataFrame) -> None:
    morphology = gpd.read_file(MORPH_PATH, layer="square_500m_morphology_base")
    drop_existing = [
        column
        for column in ["income_deprivation_score_2025", "income_deprivation_decile_2025"]
        if column in morphology.columns
    ]
    morphology = morphology.drop(columns=drop_existing).merge(
        context[
            [
                "cell_id",
                "income_deprivation_score_2025",
                "income_deprivation_decile_2025",
            ]
        ],
        on="cell_id",
        how="left",
        validate="one_to_one",
    )
    temp_path = MORPH_PATH.with_name(f"{MORPH_PATH.stem}_temp.gpkg")
    if temp_path.exists():
        temp_path.unlink()
    morphology.to_file(temp_path, layer="square_500m_morphology_base", driver="GPKG")
    temp_path.replace(MORPH_PATH)

    table = morphology.copy()
    points = table.geometry.representative_point()
    table["centroid_x"] = points.x
    table["centroid_y"] = points.y
    table.drop(columns="geometry").to_csv(MORPH_CSV, index=False)


def write_outputs(context: gpd.GeoDataFrame, metrics: dict[str, float]) -> None:
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    CONTEXT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if CONTEXT_PATH.exists():
        CONTEXT_PATH.unlink()
    context.to_file(CONTEXT_PATH, layer="square_500m_income_deprivation_2025", driver="GPKG")
    context.drop(columns="geometry").to_csv(CONTEXT_CSV, index=False)
    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        handle.write("# Income-deprivation context robustness variable\n\n")
        handle.write(
            "The 2025 English Indices of Deprivation income score is joined by 2021 LSOA code and aggregated to the 500m grid using the same LSOA population-density by intersection-area weights as the main population allocation. Higher scores indicate a higher income-deprived share.\n\n"
        )
        handle.write(
            "This variable is used only as a socioeconomic robustness control. The overall IMD is not used because its Barriers to Housing and Services domain would overlap conceptually with the accessibility outcome.\n\n"
        )
        handle.write(f"- Grid cells: {int(metrics['cells']):,}\n")
        handle.write(f"- Matched London-intersecting LSOAs: {int(metrics['lsoas']):,}\n")
        handle.write(
            f"- Zero-population cells assigned from the nearest LSOA: {int(metrics['nearest_lsoa_fallback_cells']):,}\n"
        )
        handle.write(
            f"- Maximum cell population-allocation difference from the main grid: {metrics['max_absolute_population_allocation_difference']:.6f}\n"
        )
        handle.write(
            f"- Population-weighted income deprivation score: {metrics['population_weighted_income_deprivation_score']:.4f}\n"
        )


def main() -> None:
    log("aggregating official 2025 income deprivation to the 500m grid")
    context, metrics = build_grid_context()
    write_outputs(context, metrics)
    update_morphology(context)
    log(f"wrote context grid: {CONTEXT_PATH}")
    log(f"updated morphology grid: {MORPH_PATH}")
    log(f"max population-allocation difference: {metrics['max_absolute_population_allocation_difference']:.6f}")


if __name__ == "__main__":
    main()
