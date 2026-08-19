from __future__ import annotations

import gzip
import heapq
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import numpy as np
import pandas as pd


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

BNG = "EPSG:27700"
WALK_SPEED_M_PER_MIN = 80.0
ROUTING_CUTOFF_MIN = 60.0
ROUTING_CUTOFF_M = WALK_SPEED_M_PER_MIN * ROUTING_CUTOFF_MIN
ACCESS_THRESHOLD_MIN = 15.0
SCORE_HALF_LIFE_MIN = 10.0

GRAPH_PATH = PROCESSED / "network" / "london_walk_graph_buffer_3km.pkl.gz"
NODE_PATH = PROCESSED / "network" / "london_walk_nodes_buffer_3km.gpkg"
BASE_GRID_PATH = PROCESSED / "grid" / "square_500m_london.gpkg"
FACILITY_DIR = PROCESSED / "multidomain" / "services_buffer_3km"

OUTPUT_GPKG = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
OUTPUT_LAYER = "square_500m_nine_domain_accessibility"
TABLE_DIR = OUTPUTS / "tables" / "multidomain"
GRID_CSV = TABLE_DIR / "nine_domain_accessibility_grid.csv"
DOMAIN_CSV = TABLE_DIR / "nine_domain_accessibility_summary.csv"
COUNT_CSV = TABLE_DIR / "nine_domain_count_distribution.csv"
METADATA_JSON = OUTPUTS / "metadata" / "nine_domain_accessibility.json"

# The 13 facility layers are nested in nine equally weighted service domains.
DOMAIN_LAYERS: dict[str, tuple[str, ...]] = {
    "shopping_supply": ("food_retail",),
    "dining_social": ("dining_social",),
    "basic_healthcare": ("gp_primary_care", "pharmacy"),
    "education_learning": ("primary_school", "early_years"),
    "green_public_space": ("public_park",),
    "sports_recreation": ("leisure_centre", "play_sports_ground"),
    "culture_community": ("library", "community_culture"),
    "daily_public_services": ("daily_public_services",),
    "public_transport": ("public_transport",),
}

LAYER_TIME_COLUMNS = {
    "food_retail": "t_food_retail_min",
    "dining_social": "t_dining_social_min",
    "gp_primary_care": "t_gp_primary_care_min",
    "pharmacy": "t_pharmacy_min",
    "primary_school": "t_primary_school_min",
    "early_years": "t_early_years_min",
    "public_park": "t_public_park_min",
    "leisure_centre": "t_leisure_centre_min",
    "play_sports_ground": "t_play_sports_ground_min",
    "library": "t_library_min",
    "community_culture": "t_community_culture_min",
    "daily_public_services": "t_daily_public_services_min",
    "public_transport": "t_public_transport_min",
}


def log(message: str) -> None:
    print(f"[23] {message}", flush=True)


def snap_points_to_nodes(
    points: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame
) -> pd.DataFrame:
    working = points[["geometry"]].copy()
    working["_point_order"] = np.arange(len(working))
    snapped = gpd.sjoin_nearest(
        working,
        nodes[["node_id", "geometry"]],
        how="left",
        distance_col="snap_dist_m",
    )
    snapped = snapped.sort_values(["_point_order", "snap_dist_m"])
    snapped = snapped.drop_duplicates("_point_order").set_index("_point_order")
    return snapped[["node_id", "snap_dist_m"]].sort_index().reset_index(drop=True)


def seeded_dijkstra_lengths(
    graph, initial_distances: dict[int, float], cutoff: float
) -> dict[int, float]:
    distances: dict[int, float] = {}
    seen: dict[int, float] = {}
    heap: list[tuple[float, int]] = []
    adjacency = graph._adj

    for node, initial_distance in initial_distances.items():
        if node not in adjacency or not np.isfinite(initial_distance):
            continue
        if initial_distance > cutoff:
            continue
        current = seen.get(node)
        if current is None or initial_distance < current:
            seen[node] = initial_distance
            heapq.heappush(heap, (initial_distance, node))

    while heap:
        distance, node = heapq.heappop(heap)
        if node in distances:
            continue
        distances[node] = distance
        for neighbour, edge_data in adjacency[node].items():
            new_distance = distance + float(edge_data["length_m"])
            if new_distance > cutoff or neighbour in distances:
                continue
            current = seen.get(neighbour)
            if current is None or new_distance < current:
                seen[neighbour] = new_distance
                heapq.heappush(heap, (new_distance, neighbour))
    return distances


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & (weights >= 0)
    if not valid.any() or float(weights.loc[valid].sum()) <= 0:
        return float("nan")
    return float(
        np.average(
            values.loc[valid].to_numpy(dtype=float),
            weights=weights.loc[valid].to_numpy(dtype=float),
        )
    )


def load_inputs():
    keep = [
        "cell_id",
        "cell_area_m2",
        "population_2024",
        "pop_density_km2",
        "nearest_node",
        "snap_dist_m",
        "geometry",
    ]
    grid = gpd.read_file(
        BASE_GRID_PATH, layer="square_500m_london"
    ).to_crs(BNG)[keep]
    nodes = gpd.read_file(NODE_PATH, layer="walk_nodes").to_crs(BNG)
    with gzip.open(GRAPH_PATH, "rb") as handle:
        graph = pickle.load(handle)["graph"]
    return grid, nodes, graph


def calculate_layer_times(
    grid: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame, graph
) -> tuple[gpd.GeoDataFrame, list[dict[str, float | str]]]:
    output = grid.copy()
    routing_rows: list[dict[str, float | str]] = []

    for layer, time_column in LAYER_TIME_COLUMNS.items():
        started = time.perf_counter()
        path = FACILITY_DIR / f"{layer}.gpkg"
        points = gpd.read_file(path, layer=layer).to_crs(BNG)
        points = points.loc[
            points.geometry.notna() & ~points.geometry.is_empty
        ].copy()
        if not points.geometry.geom_type.eq("Point").all():
            points["geometry"] = points.geometry.representative_point()

        snapped = snap_points_to_nodes(points, nodes)
        seeds = (
            snapped.dropna(subset=["node_id"])
            .assign(node_id=lambda frame: frame["node_id"].astype(int))
            .groupby("node_id")["snap_dist_m"]
            .min()
            .to_dict()
        )
        if not seeds:
            raise RuntimeError(f"No routable destinations found for {layer}")

        distances = seeded_dijkstra_lengths(graph, seeds, ROUTING_CUTOFF_M)
        network_distance = output["nearest_node"].map(distances).astype(float)
        output[time_column] = (
            network_distance + output["snap_dist_m"]
        ) / WALK_SPEED_M_PER_MIN

        routing_rows.append(
            {
                "facility_layer": layer,
                "facility_points": int(len(points)),
                "unique_seed_nodes": int(len(seeds)),
                "destination_snap_median_m": float(snapped["snap_dist_m"].median()),
                "destination_snap_p95_m": float(snapped["snap_dist_m"].quantile(0.95)),
                "reached_cells_within_60min": int(output[time_column].notna().sum()),
                "median_nearest_time_min": float(output[time_column].median()),
                "p95_nearest_time_min": float(output[time_column].quantile(0.95)),
            }
        )
        log(
            f"{layer}: {len(points):,} points, {len(seeds):,} seed nodes, "
            f"{output[time_column].notna().sum():,} cells reached "
            f"({time.perf_counter() - started:.1f}s)"
        )

    return output, routing_rows


def add_domain_measures(access: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    output = access.copy()
    domain_cover_columns: list[str] = []
    strict_cover_columns: list[str] = []
    domain_score_columns: list[str] = []
    domain_mean_time_columns: list[str] = []

    for domain, layers in DOMAIN_LAYERS.items():
        time_columns = [LAYER_TIME_COLUMNS[layer] for layer in layers]
        time_values = output[time_columns]

        domain_time_column = f"domain_{domain}_time_min"
        domain_cover_column = f"domain_{domain}_15min"
        strict_cover_column = f"domain_{domain}_strict_15min"
        domain_score_column = f"domain_{domain}_score"
        domain_mean_time_column = f"domain_{domain}_mean_time_min"

        # At least one constituent facility type satisfies the primary domain test.
        output[domain_time_column] = time_values.min(axis=1, skipna=True)
        output[domain_cover_column] = (
            output[domain_time_column] <= ACCESS_THRESHOLD_MIN
        ).astype("int8")
        # The strict version is retained as a sensitivity measure.
        output[strict_cover_column] = time_values.le(
            ACCESS_THRESHOLD_MIN
        ).all(axis=1).astype("int8")

        capped = time_values.fillna(ROUTING_CUTOFF_MIN).clip(
            lower=0, upper=ROUTING_CUTOFF_MIN
        )
        layer_scores = 100.0 * np.exp(
            -np.log(2.0) * capped / SCORE_HALF_LIFE_MIN
        )
        output[domain_score_column] = layer_scores.mean(axis=1)
        # A directly interpretable minute outcome: constituent layers are first
        # averaged within each domain so that dense domains do not receive more
        # weight in the city-wide mean.
        output[domain_mean_time_column] = capped.mean(axis=1)

        domain_cover_columns.append(domain_cover_column)
        strict_cover_columns.append(strict_cover_column)
        domain_score_columns.append(domain_score_column)
        domain_mean_time_columns.append(domain_mean_time_column)

    output["domains_15min_count"] = output[domain_cover_columns].sum(axis=1).astype("int8")
    output["all_9_domains_15min"] = (
        output["domains_15min_count"] == len(DOMAIN_LAYERS)
    ).astype("int8")
    output["strict_domains_15min_count"] = (
        output[strict_cover_columns].sum(axis=1).astype("int8")
    )
    output["equal_domain_score"] = output[domain_score_columns].mean(axis=1)
    output["equal_domain_mean_time_min"] = output[domain_mean_time_columns].mean(axis=1)
    return output


def make_domain_summary(access: gpd.GeoDataFrame) -> pd.DataFrame:
    population = access["population_2024"].fillna(0).clip(lower=0)
    rows = []
    for domain, layers in DOMAIN_LAYERS.items():
        covered = access[f"domain_{domain}_15min"]
        strict = access[f"domain_{domain}_strict_15min"]
        rows.append(
            {
                "domain": domain,
                "constituent_layers": " + ".join(layers),
                "cell_coverage_15min_pct": float(covered.mean() * 100),
                "population_coverage_15min_pct": weighted_mean(covered, population) * 100,
                "strict_cell_coverage_15min_pct": float(strict.mean() * 100),
                "strict_population_coverage_15min_pct": weighted_mean(strict, population) * 100,
                "cell_mean_score": float(access[f"domain_{domain}_score"].mean()),
                "population_weighted_mean_score": weighted_mean(
                    access[f"domain_{domain}_score"], population
                ),
                "cell_mean_constituent_time_min": float(
                    access[f"domain_{domain}_mean_time_min"].mean()
                ),
                "population_weighted_mean_constituent_time_min": weighted_mean(
                    access[f"domain_{domain}_mean_time_min"], population
                ),
                "cell_median_nearest_time_min": float(
                    access[f"domain_{domain}_time_min"].median()
                ),
                "population_weighted_mean_nearest_time_min": weighted_mean(
                    access[f"domain_{domain}_time_min"], population
                ),
            }
        )
    return pd.DataFrame(rows)


def make_count_distribution(access: gpd.GeoDataFrame) -> pd.DataFrame:
    total_population = float(access["population_2024"].fillna(0).clip(lower=0).sum())
    rows = []
    for count in range(10):
        subset = access.loc[access["domains_15min_count"] == count]
        population = float(subset["population_2024"].fillna(0).clip(lower=0).sum())
        rows.append(
            {
                "domains_15min_count": count,
                "grid_cells": int(len(subset)),
                "grid_cell_share_pct": len(subset) / len(access) * 100,
                "allocated_population": population,
                "population_share_pct": (
                    population / total_population * 100 if total_population > 0 else np.nan
                ),
                "median_equal_domain_score": float(subset["equal_domain_score"].median()),
            }
        )
    return pd.DataFrame(rows)


def validate(access: gpd.GeoDataFrame) -> None:
    if len(DOMAIN_LAYERS) != 9 or len(LAYER_TIME_COLUMNS) != 13:
        raise AssertionError("Expected nine domains and 13 facility layers")
    if len(access) != 6672:
        raise AssertionError(f"Expected 6,672 grid cells, found {len(access):,}")
    if access["cell_id"].duplicated().any():
        raise AssertionError("Grid cell IDs must be unique")
    if not access["domains_15min_count"].between(0, 9).all():
        raise AssertionError("Domain count outside 0-9")
    if not access["equal_domain_score"].between(0, 100).all():
        raise AssertionError("Equal-domain score outside 0-100")
    if not access["equal_domain_mean_time_min"].between(0, ROUTING_CUTOFF_MIN).all():
        raise AssertionError("Equal-domain mean time outside 0-60 minutes")
    if int(access["domains_15min_count"].max()) == 0:
        raise AssertionError("No domain was reached within 15 minutes")


def save_outputs(
    access: gpd.GeoDataFrame,
    domain_summary: pd.DataFrame,
    count_distribution: pd.DataFrame,
    routing_rows: list[dict[str, float | str]],
) -> None:
    OUTPUT_GPKG.parent.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_JSON.parent.mkdir(parents=True, exist_ok=True)

    access.to_file(OUTPUT_GPKG, layer=OUTPUT_LAYER, driver="GPKG")
    access.drop(columns="geometry").to_csv(GRID_CSV, index=False)
    domain_summary.to_csv(DOMAIN_CSV, index=False)
    count_distribution.to_csv(COUNT_CSV, index=False)

    population = access["population_2024"].fillna(0).clip(lower=0)
    metadata = {
        "generated_by": "london/scripts/23_build_nine_domain_accessibility.py",
        "grid_cells": int(len(access)),
        "allocated_population": float(population.sum()),
        "facility_layers": int(len(LAYER_TIME_COLUMNS)),
        "service_domains": int(len(DOMAIN_LAYERS)),
        "walking_speed_m_per_min": WALK_SPEED_M_PER_MIN,
        "routing_cutoff_min": ROUTING_CUTOFF_MIN,
        "access_threshold_min": ACCESS_THRESHOLD_MIN,
        "score_half_life_min": SCORE_HALF_LIFE_MIN,
        "domain_coverage_rule": "at least one constituent layer within 15 minutes",
        "domain_score_rule": "equal mean of constituent layer half-life scores",
        "overall_score_rule": "equal mean of nine domain scores",
        "cell_mean_domains_within_15min": float(access["domains_15min_count"].mean()),
        "population_weighted_mean_domains_within_15min": weighted_mean(
            access["domains_15min_count"], population
        ),
        "cell_mean_equal_domain_score": float(access["equal_domain_score"].mean()),
        "population_weighted_mean_equal_domain_score": weighted_mean(
            access["equal_domain_score"], population
        ),
        "cell_mean_equal_domain_time_min": float(
            access["equal_domain_mean_time_min"].mean()
        ),
        "population_weighted_mean_equal_domain_time_min": weighted_mean(
            access["equal_domain_mean_time_min"], population
        ),
        "cell_all_9_coverage_pct": float(access["all_9_domains_15min"].mean() * 100),
        "population_all_9_coverage_pct": weighted_mean(
            access["all_9_domains_15min"], population
        )
        * 100,
        "routing_summary": routing_rows,
    }
    METADATA_JSON.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    started = time.perf_counter()
    log("loading the 500 m grid, buffered walking graph, and graph nodes")
    grid, nodes, graph = load_inputs()
    log(
        f"loaded {len(grid):,} grid cells, {len(nodes):,} graph nodes, "
        f"and {graph.number_of_edges():,} graph edges"
    )
    access, routing_rows = calculate_layer_times(grid, nodes, graph)
    access = add_domain_measures(access)
    validate(access)
    domain_summary = make_domain_summary(access)
    count_distribution = make_count_distribution(access)
    save_outputs(access, domain_summary, count_distribution, routing_rows)
    log(f"wrote {OUTPUT_GPKG}")
    log(f"wrote {DOMAIN_CSV}")
    log(f"completed in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
