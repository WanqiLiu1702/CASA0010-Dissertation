from __future__ import annotations

import gzip
import hashlib
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

BNG = "EPSG:27700"
WALK_SPEED_M_PER_MIN = 80.0
ACCESS_THRESHOLD_MIN = 15.0
ACCESS_THRESHOLD_M = WALK_SPEED_M_PER_MIN * ACCESS_THRESHOLD_MIN
TRANSIT_SITE_CLUSTER_M = 200.0

GRAPH_PATH = PROCESSED / "network" / "london_walk_graph_buffer_3km.pkl.gz"
NODE_PATH = PROCESSED / "network" / "london_walk_nodes_buffer_3km.gpkg"
ACCESS_PATH = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_accessibility_london.gpkg"
)
ACCESS_LAYER = "square_500m_nine_domain_accessibility"
FACILITY_DIR = PROCESSED / "multidomain" / "services_buffer_3km"

OUTPUT_GPKG = (
    PROCESSED
    / "accessibility"
    / "square_500m_nine_domain_opportunity_depth_london.gpkg"
)
OUTPUT_LAYER = "square_500m_nine_domain_opportunity_depth"
TABLE_DIR = OUTPUTS / "tables" / "multidomain"
GRID_CSV = TABLE_DIR / "nine_domain_opportunity_depth_grid.csv"
SUMMARY_CSV = TABLE_DIR / "nine_domain_opportunity_depth_summary.csv"
SITE_AUDIT_CSV = TABLE_DIR / "nine_domain_opportunity_site_audit.csv"
OVERALL_CSV = TABLE_DIR / "nine_domain_opportunity_depth_overall.csv"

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


def log(message: str) -> None:
    print(f"[29] {message}", flush=True)


def normalise_name(value: object) -> str:
    text = "" if pd.isna(value) else str(value).casefold()
    return re.sub(r"[^a-z0-9]+", "", text)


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


def assign_transport_sites(points: gpd.GeoDataFrame) -> pd.Series:
    working = points[["facility_id", "name", "geometry"]].copy()
    working["_normalised_name"] = working["name"].map(normalise_name)
    working = working.sort_values("facility_id").copy()
    site_ids = pd.Series(index=working.index, dtype="object")

    for name, group in working.groupby("_normalised_name", sort=True):
        if not name:
            site_ids.loc[group.index] = group["facility_id"].map(
                lambda value: f"public_transport_access:{value}"
            )
            continue
        coordinates = np.column_stack((group.geometry.x, group.geometry.y))
        labels = DBSCAN(
            eps=TRANSIT_SITE_CLUSTER_M,
            min_samples=1,
            metric="euclidean",
        ).fit_predict(coordinates)
        name_hash = hashlib.sha1(name.encode("utf-8")).hexdigest()[:12]
        site_ids.loc[group.index] = [
            f"public_transport_site:{name_hash}:{int(label)}" for label in labels
        ]

    return site_ids.reindex(points.index)


def assign_opportunity_ids(layer: str, points: gpd.GeoDataFrame) -> pd.Series:
    if layer == "public_park":
        return "public_park_site:" + points["source_record"].astype(str)
    if layer == "public_transport":
        return assign_transport_sites(points)
    return points["source_dataset"].astype(str) + ":" + points["facility_id"].astype(str)


def load_inputs():
    access = gpd.read_file(ACCESS_PATH, layer=ACCESS_LAYER).to_crs(BNG)
    nodes = gpd.read_file(NODE_PATH, layer="walk_nodes").to_crs(BNG)
    with gzip.open(GRAPH_PATH, "rb") as handle:
        graph = pickle.load(handle)["graph"]
    return access, nodes, graph


def build_domain_events(
    nodes: gpd.GeoDataFrame,
) -> tuple[dict[int, list[tuple[str, str, float]]], pd.DataFrame]:
    events: dict[int, list[tuple[str, str, float]]] = defaultdict(list)
    audit_rows: list[dict[str, object]] = []

    for domain, layers in DOMAIN_LAYERS.items():
        domain_frames = []
        for layer in layers:
            path = FACILITY_DIR / f"{layer}.gpkg"
            points = gpd.read_file(path, layer=layer).to_crs(BNG)
            points = points.loc[
                points.geometry.notna() & ~points.geometry.is_empty
            ].copy()
            points["opportunity_id"] = assign_opportunity_ids(layer, points)
            points["source_layer"] = layer
            domain_frames.append(points)
            audit_rows.append(
                {
                    "domain": domain,
                    "facility_layer": layer,
                    "routing_points": int(len(points)),
                    "distinct_opportunities_within_layer": int(
                        points["opportunity_id"].nunique()
                    ),
                }
            )

        combined = gpd.GeoDataFrame(
            pd.concat(domain_frames, ignore_index=True), crs=BNG
        )
        snapped = snap_points_to_nodes(combined, nodes)
        valid = combined.reset_index(drop=True).copy()
        valid["node_id"] = snapped["node_id"]
        valid["destination_connector_m"] = snapped["snap_dist_m"]
        valid = valid.dropna(
            subset=["node_id", "destination_connector_m", "opportunity_id"]
        )
        valid["node_id"] = valid["node_id"].astype(int)

        for row in valid[
            ["node_id", "opportunity_id", "destination_connector_m"]
        ].itertuples(index=False):
            events[int(row.node_id)].append(
                (domain, str(row.opportunity_id), float(row.destination_connector_m))
            )

        audit_rows.append(
            {
                "domain": domain,
                "facility_layer": "__domain_total__",
                "routing_points": int(len(valid)),
                "distinct_opportunities_within_layer": int(
                    valid["opportunity_id"].nunique()
                ),
            }
        )
        log(
            f"{domain}: {len(valid):,} routable access points, "
            f"{valid['opportunity_id'].nunique():,} distinct opportunities"
        )

    return events, pd.DataFrame(audit_rows)


def calculate_for_origin(
    graph,
    origin_node: int,
    origin_connector_m: float,
    events: dict[int, list[tuple[str, str, float]]],
) -> dict[str, float | int]:
    network_cutoff = max(0.0, ACCESS_THRESHOLD_M - origin_connector_m)
    distances = nx.single_source_dijkstra_path_length(
        graph,
        origin_node,
        cutoff=network_cutoff,
        weight="length_m",
    )
    opportunity_times: dict[str, dict[str, float]] = {
        domain: {} for domain in DOMAIN_LAYERS
    }

    for node, network_distance in distances.items():
        for domain, opportunity_id, destination_connector_m in events.get(node, []):
            total_distance = (
                origin_connector_m + network_distance + destination_connector_m
            )
            if total_distance > ACCESS_THRESHOLD_M:
                continue
            time_min = total_distance / WALK_SPEED_M_PER_MIN
            existing = opportunity_times[domain].get(opportunity_id)
            if existing is None or time_min < existing:
                opportunity_times[domain][opportunity_id] = time_min

    row: dict[str, float | int] = {}
    counts = []
    for domain in DOMAIN_LAYERS:
        times = np.sort(
            np.fromiter(opportunity_times[domain].values(), dtype=float)
        )
        count = int(len(times))
        counts.append(count)
        row[f"domain_{domain}_facility_count_15min"] = count
        row[f"domain_{domain}_second_nearest_time_within_15min"] = (
            float(times[1]) if count >= 2 else np.nan
        )

    row["total_distinct_domain_facilities_15min"] = int(sum(counts))
    row["domains_with_two_facilities_15min"] = int(sum(count >= 2 for count in counts))
    row["all_9_domains_two_facilities_15min"] = int(all(count >= 2 for count in counts))
    return row


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = values.notna() & weights.notna() & weights.gt(0)
    if not valid.any():
        return float("nan")
    return float(np.average(values.loc[valid], weights=weights.loc[valid]))


def calculate_depth(
    access: gpd.GeoDataFrame,
    graph,
    events: dict[int, list[tuple[str, str, float]]],
) -> gpd.GeoDataFrame:
    rows = []
    started = time.perf_counter()
    origins = access[["cell_id", "nearest_node", "snap_dist_m"]]

    for index, origin in enumerate(origins.itertuples(index=False), start=1):
        metrics = calculate_for_origin(
            graph,
            int(origin.nearest_node),
            float(origin.snap_dist_m),
            events,
        )
        metrics["cell_id"] = origin.cell_id
        rows.append(metrics)
        if index % 250 == 0 or index == len(origins):
            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed > 0 else 0
            remaining = (len(origins) - index) / rate if rate > 0 else np.nan
            log(
                f"processed {index:,}/{len(origins):,} origins "
                f"({elapsed / 60:.1f} min elapsed, {remaining / 60:.1f} min remaining)"
            )

    metrics = pd.DataFrame(rows)
    keep = ["cell_id", "population_2024", "geometry"]
    output = access[keep].merge(metrics, on="cell_id", how="left", validate="one_to_one")

    for domain in DOMAIN_LAYERS:
        derived = output[f"domain_{domain}_facility_count_15min"].ge(1).astype(int)
        expected = access.set_index("cell_id")[f"domain_{domain}_15min"].reindex(
            output["cell_id"]
        ).to_numpy(dtype=int)
        mismatches = int(np.sum(derived.to_numpy(dtype=int) != expected))
        if mismatches:
            raise RuntimeError(
                f"{domain}: {mismatches} cells disagree with canonical >=1 coverage"
            )
    return gpd.GeoDataFrame(output, geometry="geometry", crs=access.crs)


def summarise(output: gpd.GeoDataFrame) -> pd.DataFrame:
    population = output["population_2024"].fillna(0).clip(lower=0)
    rows = []
    for domain in DOMAIN_LAYERS:
        count = output[f"domain_{domain}_facility_count_15min"]
        at_least_one = count.ge(1).astype(int)
        at_least_two = count.ge(2).astype(int)
        rows.append(
            {
                "domain": domain,
                "cell_coverage_at_least_1_pct": float(at_least_one.mean() * 100),
                "population_coverage_at_least_1_pct": float(
                    weighted_mean(at_least_one, population) * 100
                ),
                "cell_coverage_at_least_2_pct": float(at_least_two.mean() * 100),
                "population_coverage_at_least_2_pct": float(
                    weighted_mean(at_least_two, population) * 100
                ),
                "cell_mean_facility_count_15min": float(count.mean()),
                "population_weighted_mean_facility_count_15min": float(
                    weighted_mean(count, population)
                ),
                "cell_median_facility_count_15min": float(count.median()),
            }
        )
    return pd.DataFrame(rows)


def summarise_overall(output: gpd.GeoDataFrame) -> pd.DataFrame:
    population = output["population_2024"].fillna(0).clip(lower=0)
    total = output["total_distinct_domain_facilities_15min"]
    two_domains = output["domains_with_two_facilities_15min"]
    all_nine_two = output["all_9_domains_two_facilities_15min"]
    return pd.DataFrame(
        [
            {
                "cell_mean_total_distinct_domain_facilities_15min": float(
                    total.mean()
                ),
                "population_weighted_mean_total_distinct_domain_facilities_15min": float(
                    weighted_mean(total, population)
                ),
                "cell_mean_domains_with_two_facilities_15min": float(
                    two_domains.mean()
                ),
                "population_weighted_mean_domains_with_two_facilities_15min": float(
                    weighted_mean(two_domains, population)
                ),
                "cell_all_9_domains_two_facilities_15min_pct": float(
                    all_nine_two.mean() * 100
                ),
                "population_all_9_domains_two_facilities_15min_pct": float(
                    weighted_mean(all_nine_two, population) * 100
                ),
            }
        ]
    )


def write_outputs(
    output: gpd.GeoDataFrame,
    summary: pd.DataFrame,
    overall: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_GPKG.parent.mkdir(parents=True, exist_ok=True)
    output.to_file(OUTPUT_GPKG, layer=OUTPUT_LAYER, driver="GPKG")
    output.drop(columns="geometry").to_csv(GRID_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    overall.to_csv(OVERALL_CSV, index=False)
    audit.to_csv(SITE_AUDIT_CSV, index=False)
    log(f"wrote {OUTPUT_GPKG}")
    log(f"wrote {SUMMARY_CSV}")
    log(f"wrote {OVERALL_CSV}")
    log(f"wrote {SITE_AUDIT_CSV}")


def main() -> None:
    access, nodes, graph = load_inputs()
    events, audit = build_domain_events(nodes)
    output = calculate_depth(access, graph, events)
    summary = summarise(output)
    overall = summarise_overall(output)
    write_outputs(output, summary, overall, audit)


if __name__ == "__main__":
    main()
