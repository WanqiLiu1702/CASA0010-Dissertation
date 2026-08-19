from __future__ import annotations

import gzip
import heapq
import pickle
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
from pyproj import Transformer
from sklearn.cluster import DBSCAN
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union


LONDON = ROOT / "london"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"
DOCS = LONDON / "docs"

BNG = "EPSG:27700"

GRID_PATH = PROCESSED / "grid" / "square_500m_london.gpkg"
BOROUGH_PATH = PROCESSED / "boundaries" / "london_boroughs.gpkg"
GRAPH_CACHE = PROCESSED / "network" / "london_walk_graph_buffer_3km.pkl.gz"
GRAPH_CORE_CACHE = PROCESSED / "network" / "london_walk_graph.pkl.gz"
WALK_NODES_PATH = PROCESSED / "network" / "london_walk_nodes_buffer_3km.gpkg"
GREENSPACE_SITES_PATH = PROCESSED / "services" / "greenspace_sites_public_park_london.gpkg"
OSM_PBF = LONDON / "raw_data" / "osm" / "greater-london-latest.osm.pbf"
TOWN_CENTRES_URL = "https://data.london.gov.uk/download/e55z7/84b3939e-c301-48e5-85e0-31699b1cb751/Town_Centres_Boundaries.gpkg"
TOWN_CENTRES_RAW_PATH = LONDON / "raw_data" / "town_centres" / "Town_Centres_Boundaries.gpkg"

OUT_DIR = PROCESSED / "morphology"
TABLE_DIR = OUTPUTS / "tables" / "morphology"
OUT_PATH = OUT_DIR / "square_500m_morphology_base_london.gpkg"
OUT_CSV = TABLE_DIR / "square_500m_morphology_base_london.csv"
SUMMARY_CSV = TABLE_DIR / "morphology_variable_summary.csv"
REPORT_PATH = DOCS / "urban_morphology_indicators_progress.md"
OSM_POI_CACHE = OUT_DIR / "osm_poi_categories_london.gpkg"
OSM_BUILDING_CACHE = OUT_DIR / "osm_building_footprints_london.gpkg"
TOPOLOGICAL_SEGMENT_CACHE = OUT_DIR / "osm_topological_walk_segments_london.gpkg"
OSM_BLOCK_CACHE = OUT_DIR / "osm_street_blocks_london.gpkg"
TOWN_CENTRES_CACHE = OUT_DIR / "gla_town_centres_london.gpkg"
LOCAL_REACH_CACHE = TABLE_DIR / "local_network_reach_800m.csv"
BLOCK_METRICS_CACHE = TABLE_DIR / "street_block_structure_indicators.csv"
LOCAL_REACH_CUTOFF_M = 800.0
INTERSECTION_CONSOLIDATION_M = 15.0
MIN_BLOCK_AREA_M2 = 200.0
MAX_BLOCK_AREA_M2 = 2_000_000.0

MORPHOLOGY_VARIABLES = [
    ("population_density_km2", "people per km2"),
    ("building_coverage_ratio", "building footprint share"),
    ("street_intersection_density_km2", "intersections per km2"),
    ("street_length_density_km_per_km2", "km of walkable street per km2"),
    ("mean_street_segment_length_m", "metres between topological intersections/endpoints"),
    ("mean_block_area_m2", "m2"),
    ("block_compactness_index", "0-1 compactness index"),
    ("local_network_reach_800m_km", "km reachable within 800m network distance"),
    ("distance_to_charing_cross_km", "km"),
    ("distance_to_nearest_town_centre_km", "km"),
    ("poi_density_km2", "POIs per km2"),
    ("poi_diversity_shannon", "Shannon entropy"),
    ("poi_diversity_evenness", "Pielou evenness"),
    (
        "poi_context_diversity_shannon",
        "Shannon entropy excluding retail and healthcare outcome categories",
    ),
    (
        "poi_context_diversity_evenness",
        "Pielou evenness excluding retail and healthcare outcome categories",
    ),
    ("green_space_area_share", "share of cell area"),
]

DIAGNOSTIC_VARIABLES = [
    ("population_density_log1p", "log1p people per km2"),
    ("population_density_z", "standard deviations"),
    ("street_intersection_count", "count"),
    ("street_intersection_count_raw", "raw OSM graph-node count"),
    ("street_intersection_density_raw_km2", "raw OSM graph nodes per km2"),
    ("street_length_km_midpoint", "km"),
    ("street_edge_count_midpoint", "count"),
    ("mean_raw_edge_length_m", "metres between consecutive OSM nodes"),
    ("street_connectivity_intersections_per_km", "intersections per km of walkable street"),
    ("block_count", "count"),
    ("median_block_area_m2", "m2"),
    ("block_area_total_m2", "m2"),
    ("mean_block_perimeter_m", "m"),
    ("local_network_reach_800m_nodes", "nodes reachable within 800m network distance"),
    ("local_network_reach_800m_edges", "edges reachable within 800m network distance"),
    ("within_town_centre", "binary"),
    ("poi_count", "count"),
    ("poi_category_richness", "count"),
    ("poi_diversity_fixed_category_normalized", "Shannon entropy divided by ln(8)"),
    ("building_footprint_area_m2", "m2"),
    ("building_count", "count"),
    ("green_space_area_m2", "m2"),
]

POI_CATEGORY_ORDER = [
    "retail",
    "food_drink",
    "healthcare",
    "education",
    "culture_leisure",
    "civic_services",
    "transport",
    "office_work",
]

POI_CONTEXT_CATEGORY_ORDER = [
    category for category in POI_CATEGORY_ORDER if category not in {"retail", "healthcare"}
]

RETAIL_EXCLUDE = {"vacant", "yes", "no"}
FOOD_DRINK_AMENITIES = {"restaurant", "cafe", "fast_food", "pub", "bar", "biergarten", "ice_cream"}
HEALTH_AMENITIES = {"hospital", "clinic", "doctors", "dentist", "pharmacy"}
EDUCATION_AMENITIES = {"school", "college", "university", "kindergarten", "language_school", "music_school"}
CULTURE_LEISURE_AMENITIES = {
    "arts_centre",
    "cinema",
    "community_centre",
    "events_venue",
    "library",
    "social_centre",
    "theatre",
}
CULTURE_LEISURE_TOURISM = {"attraction", "gallery", "museum", "theme_park", "zoo"}
CULTURE_LEISURE_LEISURE = {"fitness_centre", "sports_centre", "stadium", "swimming_pool", "water_park"}
CIVIC_AMENITIES = {
    "bank",
    "courthouse",
    "fire_station",
    "place_of_worship",
    "police",
    "post_office",
    "public_building",
    "townhall",
}
TRANSPORT_AMENITIES = {"bus_station", "ferry_terminal"}
TRANSPORT_PUBLIC = {"platform", "station", "stop_position"}
TRANSPORT_RAILWAY = {"halt", "station", "subway_entrance", "tram_stop"}

BLOCK_BOUNDARY_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "pedestrian",
    "road",
}

TOWN_CENTRE_CLASS_PRIORITY = {
    "International": 1,
    "Metropolitan": 2,
    "Major": 3,
    "District": 4,
    "District Centre": 4,
    "Local Centre": 5,
    "CAZ retail cluster": 6,
    "Unclassified": 7,
}


def log(message: str) -> None:
    print(f"[06] {message}", flush=True)


def write_gpkg(gdf: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")


def assign_borough_context(access: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    boroughs = gpd.read_file(BOROUGH_PATH, layer="london_boroughs").to_crs(access.crs)
    points = gpd.GeoDataFrame(
        access[["cell_id"]].copy(),
        geometry=access.geometry.representative_point(),
        crs=access.crs,
    )
    joined = gpd.sjoin(
        points,
        boroughs[["name", "ons_inner", "geometry"]],
        how="left",
        predicate="within",
    )
    context = joined[["cell_id", "name", "ons_inner"]].rename(
        columns={"name": "borough", "ons_inner": "inner_outer"}
    )
    out = access.merge(context, on="cell_id", how="left")
    out["inner_outer"] = out["inner_outer"].map({"T": "Inner London", "F": "Outer London"}).fillna(out["inner_outer"])
    return out


def consolidate_intersection_nodes(
    intersections: gpd.GeoDataFrame,
    distance_m: float = INTERSECTION_CONSOLIDATION_M,
) -> gpd.GeoDataFrame:
    if intersections.empty:
        return gpd.GeoDataFrame(
            {"intersection_cluster_size": []}, geometry=[], crs=intersections.crs
        )

    coordinates = np.column_stack(
        [intersections.geometry.x.to_numpy(), intersections.geometry.y.to_numpy()]
    )
    labels = DBSCAN(eps=distance_m, min_samples=1, algorithm="ball_tree").fit_predict(coordinates)
    clustered = pd.DataFrame(
        {
            "cluster": labels,
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
        }
    )
    centres = (
        clustered.groupby("cluster", as_index=False)
        .agg(x=("x", "mean"), y=("y", "mean"), intersection_cluster_size=("cluster", "size"))
    )
    return gpd.GeoDataFrame(
        centres[["intersection_cluster_size"]],
        geometry=gpd.points_from_xy(centres["x"], centres["y"]),
        crs=intersections.crs,
    )


def build_topological_segments(graph, node_xy: dict[int, tuple[float, float]], crs: str) -> gpd.GeoDataFrame:
    if TOPOLOGICAL_SEGMENT_CACHE.exists():
        segments = gpd.read_file(
            TOPOLOGICAL_SEGMENT_CACHE,
            layer="osm_topological_walk_segments_london",
        ).to_crs(crs)
        log(f"loaded cached topological walk segments: {len(segments):,}")
        return segments

    log("collapsing degree-2 OSM nodes into topological street segments")
    adjacency = graph._adj
    degree = dict(graph.degree())
    terminal_nodes = {node for node, value in degree.items() if value != 2}
    visited_edges: set[tuple[int, int]] = set()
    rows: list[dict[str, object]] = []

    def edge_key(left: int, right: int) -> tuple[int, int]:
        return (left, right) if left < right else (right, left)

    for start in terminal_nodes:
        for first, edge_data in adjacency[start].items():
            key = edge_key(start, first)
            if key in visited_edges:
                continue

            path = [start, first]
            visited_edges.add(key)
            total_length = float(edge_data.get("length_m", 0.0))
            previous = start
            current = first

            while current not in terminal_nodes:
                next_nodes = [node for node in adjacency[current] if node != previous]
                if len(next_nodes) != 1:
                    break
                next_node = next_nodes[0]
                next_key = edge_key(current, next_node)
                if next_key in visited_edges:
                    break
                visited_edges.add(next_key)
                total_length += float(adjacency[current][next_node].get("length_m", 0.0))
                path.append(next_node)
                previous, current = current, next_node

            coordinates = [node_xy.get(node) for node in path]
            if any(value is None for value in coordinates):
                continue
            line = LineString(coordinates)
            if line.is_empty or not np.isfinite(total_length) or total_length <= 0:
                continue
            rows.append(
                {
                    "segment_id": len(rows) + 1,
                    "segment_length_m": total_length,
                    "geometry": line,
                }
            )

    segments = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    write_gpkg(segments, TOPOLOGICAL_SEGMENT_CACHE, "osm_topological_walk_segments_london")
    log(f"cached topological walk segments: {len(segments):,}")
    return segments


def add_street_network_indicators(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating street-network indicators from OSM walking graph")
    with gzip.open(GRAPH_CACHE, "rb") as f:
        payload = pickle.load(f)
    graph = payload["graph"]
    node_xy = payload["node_xy"]

    nodes = gpd.read_file(WALK_NODES_PATH, layer="walk_nodes").to_crs(grid.crs)
    degree = dict(graph.degree())
    nodes["degree"] = nodes["node_id"].map(degree).fillna(0).astype(int)

    intersections = nodes.loc[nodes["degree"].ge(3), ["node_id", "degree", "geometry"]].copy()
    raw_joined = gpd.sjoin(
        intersections,
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    raw_counts = (
        raw_joined.groupby("cell_id", as_index=False)
        .size()
        .rename(columns={"size": "street_intersection_count_raw"})
    )

    consolidated_intersections = consolidate_intersection_nodes(intersections)
    joined = gpd.sjoin(
        consolidated_intersections,
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    counts = (
        joined.groupby("cell_id", as_index=False)
        .size()
        .rename(columns={"size": "street_intersection_count"})
    )

    out = grid.merge(counts, on="cell_id", how="left").merge(raw_counts, on="cell_id", how="left")
    out["street_intersection_count"] = out["street_intersection_count"].fillna(0).astype(int)
    out["street_intersection_count_raw"] = out["street_intersection_count_raw"].fillna(0).astype(int)
    out["street_intersection_density_km2"] = out["street_intersection_count"] / (
        out["cell_area_m2"] / 1_000_000
    )
    out["street_intersection_density_raw_km2"] = out["street_intersection_count_raw"] / (
        out["cell_area_m2"] / 1_000_000
    )

    edge_lengths: list[float] = []
    edge_midpoints: list[Point] = []
    for u, v, data in graph.edges(data=True):
        xy_u = node_xy.get(u)
        xy_v = node_xy.get(v)
        if xy_u is None or xy_v is None:
            continue
        length_m = float(data.get("length_m", 0))
        if not np.isfinite(length_m) or length_m <= 0:
            continue
        edge_lengths.append(length_m)
        edge_midpoints.append(Point((xy_u[0] + xy_v[0]) / 2, (xy_u[1] + xy_v[1]) / 2))

    edges = gpd.GeoDataFrame({"edge_length_m": edge_lengths}, geometry=edge_midpoints, crs=grid.crs)
    edge_joined = gpd.sjoin(
        edges,
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="within",
    )
    length = (
        edge_joined.groupby("cell_id", as_index=False)
        .agg(
            street_length_m_midpoint=("edge_length_m", "sum"),
            street_edge_count_midpoint=("edge_length_m", "size"),
        )
    )
    out = out.merge(length, on="cell_id", how="left")
    out["street_length_m_midpoint"] = out["street_length_m_midpoint"].fillna(0)
    out["street_edge_count_midpoint"] = out["street_edge_count_midpoint"].fillna(0).astype(int)
    out["street_length_km_midpoint"] = out["street_length_m_midpoint"] / 1_000
    out["street_length_density_km_per_km2"] = out["street_length_km_midpoint"] / (
        out["cell_area_m2"] / 1_000_000
    )
    out["street_connectivity_intersections_per_km"] = np.divide(
        out["street_intersection_count"],
        out["street_length_km_midpoint"],
        out=np.zeros(len(out), dtype=float),
        where=out["street_length_km_midpoint"].to_numpy() > 0,
    )
    out["mean_raw_edge_length_m"] = np.divide(
        out["street_length_m_midpoint"],
        out["street_edge_count_midpoint"],
        out=np.zeros(len(out), dtype=float),
        where=out["street_edge_count_midpoint"].to_numpy() > 0,
    )

    segments = build_topological_segments(graph, node_xy, str(grid.crs))
    segment_joined = gpd.sjoin(
        segments[["segment_id", "segment_length_m", "geometry"]],
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="intersects",
    ).drop_duplicates(["segment_id", "cell_id"])
    segment_metrics = (
        segment_joined.groupby("cell_id", as_index=False)
        .agg(
            topological_street_segment_count=("segment_id", "count"),
            mean_street_segment_length_m=("segment_length_m", "mean"),
            median_street_segment_length_m=("segment_length_m", "median"),
        )
    )
    out = out.merge(segment_metrics, on="cell_id", how="left")
    out["topological_street_segment_count"] = out["topological_street_segment_count"].fillna(0).astype(int)
    out["mean_street_segment_length_m"] = out["mean_street_segment_length_m"].fillna(0.0)
    out["median_street_segment_length_m"] = out["median_street_segment_length_m"].fillna(0.0)
    out = add_local_network_reach(out, graph)
    return out


def dijkstra_distances_within_cutoff(graph, source: int, cutoff_m: float) -> dict[int, float]:
    distances: dict[int, float] = {}
    seen: dict[int, float] = {source: 0.0}
    heap: list[tuple[float, int]] = [(0.0, source)]
    adjacency = graph._adj

    while heap:
        distance, node = heapq.heappop(heap)
        if node in distances:
            continue
        distances[node] = distance

        for neighbour, edge_data in adjacency[node].items():
            new_distance = distance + edge_data["length_m"]
            if new_distance > cutoff_m or neighbour in distances:
                continue
            current = seen.get(neighbour)
            if current is None or new_distance < current:
                seen[neighbour] = new_distance
                heapq.heappush(heap, (new_distance, neighbour))

    return distances


def add_local_network_reach(grid: gpd.GeoDataFrame, graph) -> gpd.GeoDataFrame:
    if LOCAL_REACH_CACHE.exists():
        reach = pd.read_csv(LOCAL_REACH_CACHE)
        log(f"loaded cached local network reach: {LOCAL_REACH_CACHE}")
    else:
        log(f"calculating local network reach within {LOCAL_REACH_CUTOFF_M:.0f}m")
        rows = []
        adjacency = graph._adj
        for idx, row in grid[["cell_id", "nearest_node"]].iterrows():
            node = row["nearest_node"]
            if pd.isna(node) or int(node) not in adjacency:
                rows.append(
                    {
                        "cell_id": row["cell_id"],
                        "local_network_reach_800m_km": 0.0,
                        "local_network_reach_800m_nodes": 0,
                        "local_network_reach_800m_edges": 0,
                    }
                )
                continue

            distances = dijkstra_distances_within_cutoff(graph, int(node), LOCAL_REACH_CUTOFF_M)
            reachable_nodes = set(distances)
            total_length_m = 0.0
            edge_count = 0
            for u in reachable_nodes:
                for v, edge_data in adjacency[u].items():
                    if v in reachable_nodes and u < v:
                        total_length_m += float(edge_data["length_m"])
                        edge_count += 1
            rows.append(
                {
                    "cell_id": row["cell_id"],
                    "local_network_reach_800m_km": total_length_m / 1_000,
                    "local_network_reach_800m_nodes": len(reachable_nodes),
                    "local_network_reach_800m_edges": edge_count,
                }
            )
            if (idx + 1) % 500 == 0:
                log(f"  local reach processed {idx + 1:,}/{len(grid):,} cells")

        reach = pd.DataFrame(rows)
        LOCAL_REACH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        reach.to_csv(LOCAL_REACH_CACHE, index=False)
        log(f"cached local network reach: {LOCAL_REACH_CACHE}")

    out = grid.merge(reach, on="cell_id", how="left")
    for column in ["local_network_reach_800m_km", "local_network_reach_800m_nodes", "local_network_reach_800m_edges"]:
        out[column] = out[column].fillna(0)
    return out


class StreetBlockLineHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows: list[dict[str, object]] = []

    def way(self, way):
        highway = way.tags.get("highway")
        if highway not in BLOCK_BOUNDARY_HIGHWAYS:
            return
        if way.tags.get("access") in {"no", "private"}:
            return

        coordinates = []
        for node in way.nodes:
            try:
                if node.location.valid():
                    coordinates.append((node.location.lon, node.location.lat))
            except osmium.InvalidLocationError:
                continue
        if len(coordinates) < 2:
            return
        self.rows.append(
            {
                "osm_id": int(way.id),
                "highway": highway,
                "geometry": LineString(coordinates),
            }
        )


def load_or_build_walk_blocks(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if OSM_BLOCK_CACHE.exists():
        blocks = gpd.read_file(OSM_BLOCK_CACHE, layer="osm_street_blocks_london").to_crs(grid.crs)
        log(f"loaded cached OSM street blocks: {len(blocks):,}")
        return blocks

    log("extracting OSM street centre-lines for block polygonization")
    handler = StreetBlockLineHandler()
    handler.apply_file(str(OSM_PBF), locations=True)
    streets = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs="EPSG:4326").to_crs(grid.crs)
    grid_union = grid.geometry.union_all() if hasattr(grid.geometry, "union_all") else grid.geometry.unary_union
    streets = streets.loc[streets.geometry.intersects(grid_union.buffer(100))].copy()
    log(f"noding and polygonizing {len(streets):,} street centre-lines")
    noded_linework = unary_union(streets.geometry.to_list())

    grid_union = grid.geometry.union_all() if hasattr(grid.geometry, "union_all") else grid.geometry.unary_union
    rows = []
    for block_id, polygon in enumerate(polygonize(noded_linework), start=1):
        if polygon.is_empty:
            continue
        area_m2 = float(polygon.area)
        if area_m2 < MIN_BLOCK_AREA_M2 or area_m2 > MAX_BLOCK_AREA_M2:
            continue
        point = polygon.representative_point()
        if not point.within(grid_union):
            continue
        perimeter_m = float(polygon.length)
        compactness = (
            (4 * np.pi * area_m2 / (perimeter_m**2))
            if perimeter_m > 0
            else np.nan
        )
        rows.append(
            {
                "block_id": block_id,
                "block_area_m2": area_m2,
                "block_perimeter_m": perimeter_m,
                "block_compactness_index": compactness,
                "geometry": polygon,
            }
        )
        if len(rows) % 50_000 == 0:
            log(f"  kept {len(rows):,} block polygons")

    blocks = gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)
    write_gpkg(blocks, OSM_BLOCK_CACHE, "osm_street_blocks_london")
    log(f"cached OSM street blocks: {len(blocks):,}")
    return blocks


def add_block_structure_indicators(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if BLOCK_METRICS_CACHE.exists():
        metrics = pd.read_csv(BLOCK_METRICS_CACHE)
        log(f"loaded cached block structure indicators: {BLOCK_METRICS_CACHE}")
    else:
        log("calculating block size and compactness indicators")
        blocks = load_or_build_walk_blocks(grid)
        if blocks.empty:
            metrics = pd.DataFrame(columns=[
                "cell_id",
                "block_count",
                "mean_block_area_m2",
                "median_block_area_m2",
                "block_area_total_m2",
                "mean_block_perimeter_m",
                "block_compactness_index",
            ])
        else:
            joined = gpd.sjoin(
                blocks[["block_id", "block_area_m2", "block_perimeter_m", "block_compactness_index", "geometry"]],
                grid[["cell_id", "geometry"]],
                how="inner",
                predicate="intersects",
            )
            cell_geometries = grid.geometry.loc[joined["index_right"].to_numpy()].reset_index(drop=True)
            block_geometries = joined.geometry.reset_index(drop=True)
            joined = joined.reset_index(drop=True)
            joined["block_overlap_area_m2"] = block_geometries.intersection(cell_geometries).area
            joined = joined.loc[joined["block_overlap_area_m2"].gt(0)].copy()
            joined["weighted_block_area"] = joined["block_area_m2"] * joined["block_overlap_area_m2"]
            joined["weighted_block_perimeter"] = joined["block_perimeter_m"] * joined["block_overlap_area_m2"]
            joined["weighted_block_compactness"] = (
                joined["block_compactness_index"] * joined["block_overlap_area_m2"]
            )
            metrics = (
                joined.groupby("cell_id", as_index=False)
                .agg(
                    block_count=("block_id", "nunique"),
                    overlap_area_sum=("block_overlap_area_m2", "sum"),
                    weighted_block_area_sum=("weighted_block_area", "sum"),
                    median_block_area_m2=("block_area_m2", "median"),
                    weighted_block_perimeter_sum=("weighted_block_perimeter", "sum"),
                    weighted_block_compactness_sum=("weighted_block_compactness", "sum"),
                )
            )
            metrics["mean_block_area_m2"] = (
                metrics["weighted_block_area_sum"] / metrics["overlap_area_sum"]
            )
            metrics["block_area_total_m2"] = metrics["overlap_area_sum"]
            metrics["mean_block_perimeter_m"] = (
                metrics["weighted_block_perimeter_sum"] / metrics["overlap_area_sum"]
            )
            metrics["block_compactness_index"] = (
                metrics["weighted_block_compactness_sum"] / metrics["overlap_area_sum"]
            )
            metrics = metrics.drop(
                columns=[
                    "overlap_area_sum",
                    "weighted_block_area_sum",
                    "weighted_block_perimeter_sum",
                    "weighted_block_compactness_sum",
                ]
            )

        BLOCK_METRICS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(BLOCK_METRICS_CACHE, index=False)
        log(f"cached block structure indicators: {BLOCK_METRICS_CACHE}")

    out = grid.merge(metrics, on="cell_id", how="left")
    out["block_count"] = out["block_count"].fillna(0).astype(int)
    numeric_columns = [
        "mean_block_area_m2",
        "median_block_area_m2",
        "block_area_total_m2",
        "mean_block_perimeter_m",
        "block_compactness_index",
    ]
    for column in numeric_columns:
        out[column] = out[column].replace([np.inf, -np.inf], np.nan)
    out["block_area_total_m2"] = out["block_area_total_m2"].fillna(0.0)
    return out


def add_centrality_indicator(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating distance to Charing Cross")
    transformer = Transformer.from_crs("EPSG:4326", BNG, always_xy=True)
    centre_x, centre_y = transformer.transform(-0.1277, 51.5073)
    centre = Point(centre_x, centre_y)
    out = grid.copy()
    out["distance_to_charing_cross_km"] = out.geometry.representative_point().distance(centre) / 1_000
    return out


def ensure_town_centres_source() -> None:
    if TOWN_CENTRES_RAW_PATH.exists():
        return
    log("downloading GLA town centre boundaries")
    TOWN_CENTRES_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(TOWN_CENTRES_URL, TOWN_CENTRES_RAW_PATH)


def load_town_centres(crs: str) -> gpd.GeoDataFrame:
    ensure_town_centres_source()
    centres = gpd.read_file(TOWN_CENTRES_RAW_PATH, layer="town_centres")
    centres = centres.loc[centres.geometry.notna() & ~centres.geometry.is_empty].copy()
    invalid = ~centres.geometry.is_valid
    if invalid.any():
        centres.loc[invalid, "geometry"] = centres.loc[invalid, "geometry"].buffer(0)
    centres = centres.to_crs(crs)
    centres["classification_priority"] = (
        centres["classification"].map(TOWN_CENTRE_CLASS_PRIORITY).fillna(99).astype(int)
    )
    keep = [
        "OBJECTID",
        "sitename",
        "borough",
        "classification",
        "classification_priority",
        "geometry",
    ]
    centres = centres[keep].copy()
    write_gpkg(centres, TOWN_CENTRES_CACHE, "gla_town_centres_london")
    log(f"loaded GLA town centres: {len(centres):,}")
    return centres


def add_town_centre_distance_indicator(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating distance to nearest GLA town centre")
    centres = load_town_centres(grid.crs)
    points = gpd.GeoDataFrame(
        grid[["cell_id"]].copy(),
        geometry=grid.geometry.representative_point(),
        crs=grid.crs,
    )
    nearest = gpd.sjoin_nearest(
        points,
        centres,
        how="left",
        distance_col="distance_to_nearest_town_centre_m",
    )
    nearest = nearest.sort_values(
        ["cell_id", "distance_to_nearest_town_centre_m", "classification_priority", "OBJECTID"]
    ).drop_duplicates("cell_id")
    nearest = nearest[
        [
            "cell_id",
            "distance_to_nearest_town_centre_m",
            "sitename",
            "borough",
            "classification",
        ]
    ].rename(
        columns={
            "sitename": "nearest_town_centre_name",
            "borough": "nearest_town_centre_borough",
            "classification": "nearest_town_centre_classification",
        }
    )
    nearest["distance_to_nearest_town_centre_km"] = (
        nearest["distance_to_nearest_town_centre_m"] / 1_000
    )
    nearest["within_town_centre"] = nearest["distance_to_nearest_town_centre_m"].le(1e-6).astype(int)
    nearest = nearest.drop(columns="distance_to_nearest_town_centre_m")

    out = grid.merge(nearest, on="cell_id", how="left")
    out["within_town_centre"] = out["within_town_centre"].fillna(0).astype(int)
    return out


class OSMBuildingHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows: list[dict[str, object]] = []

    def way(self, way):
        building = way.tags.get("building")
        if not building or building == "no":
            return

        coords = []
        for node in way.nodes:
            try:
                if node.location.valid():
                    coords.append((node.location.lon, node.location.lat))
            except osmium.InvalidLocationError:
                continue

        if len(coords) < 4 or coords[0] != coords[-1]:
            return

        try:
            polygon = Polygon(coords)
            if polygon.is_empty or not polygon.is_valid:
                polygon = polygon.buffer(0)
            if polygon.is_empty:
                return
        except Exception:
            return

        self.rows.append(
            {
                "osm_type": "way",
                "osm_id": int(way.id),
                "building": building,
                "geometry": polygon,
            }
        )


def load_or_build_osm_buildings(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if OSM_BUILDING_CACHE.exists():
        buildings = gpd.read_file(OSM_BUILDING_CACHE, layer="osm_building_footprints_london").to_crs(grid.crs)
        log(f"loaded cached OSM building footprints: {len(buildings):,}")
        return buildings

    if not OSM_PBF.exists():
        raise FileNotFoundError(OSM_PBF)

    log(f"extracting OSM building footprints from {OSM_PBF.name}")
    handler = OSMBuildingHandler()
    handler.apply_file(str(OSM_PBF), locations=True)
    buildings = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs="EPSG:4326").to_crs(grid.crs)
    grid_union = grid.geometry.union_all() if hasattr(grid.geometry, "union_all") else grid.geometry.unary_union
    buildings = buildings.loc[buildings.geometry.intersects(grid_union)].drop_duplicates(subset=["osm_type", "osm_id"]).copy()
    buildings["building_area_m2"] = buildings.geometry.area

    OSM_BUILDING_CACHE.parent.mkdir(parents=True, exist_ok=True)
    write_gpkg(buildings, OSM_BUILDING_CACHE, "osm_building_footprints_london")
    log(f"cached OSM building footprints: {len(buildings):,}")
    return buildings


def add_building_coverage_ratio(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating building coverage ratio")
    buildings = load_or_build_osm_buildings(grid)
    joined = gpd.sjoin(
        buildings[["geometry"]],
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="intersects",
    )

    if joined.empty:
        out = grid.copy()
        out["building_footprint_area_m2"] = 0.0
        out["building_count"] = 0
        out["building_coverage_ratio"] = 0.0
        return out

    cell_geometries = grid.geometry.loc[joined["index_right"].to_numpy()].reset_index(drop=True)
    building_geometries = joined.geometry.reset_index(drop=True)
    joined = joined.reset_index(drop=True)
    joined["building_intersection_area_m2"] = building_geometries.intersection(cell_geometries).area
    area = (
        joined.groupby("cell_id", as_index=False)
        .agg(
            building_footprint_area_m2=("building_intersection_area_m2", "sum"),
            building_count=("building_intersection_area_m2", "size"),
        )
    )

    out = grid.merge(area, on="cell_id", how="left")
    out["building_footprint_area_m2"] = out["building_footprint_area_m2"].fillna(0.0)
    out["building_count"] = out["building_count"].fillna(0).astype(int)
    out["building_coverage_ratio"] = (out["building_footprint_area_m2"] / out["cell_area_m2"]).clip(upper=1)
    return out


def add_green_space_area_share(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating green-space area share")
    greenspace = gpd.read_file(GREENSPACE_SITES_PATH, layer="greenspace_sites_public_park").to_crs(grid.crs)
    greenspace = greenspace.loc[~greenspace.geometry.is_empty & greenspace.geometry.notna()].copy()
    green_union = greenspace.geometry.union_all() if hasattr(greenspace.geometry, "union_all") else greenspace.geometry.unary_union

    out = grid.copy()
    out["green_space_area_m2"] = out.geometry.intersection(green_union).area
    out["green_space_area_share"] = (out["green_space_area_m2"] / out["cell_area_m2"]).clip(upper=1)
    return out


def classify_osm_poi(tags) -> str | None:
    amenity = tags.get("amenity")
    shop = tags.get("shop")
    tourism = tags.get("tourism")
    leisure = tags.get("leisure")
    public_transport = tags.get("public_transport")
    railway = tags.get("railway")
    office = tags.get("office")
    healthcare = tags.get("healthcare")

    if shop and shop not in RETAIL_EXCLUDE:
        return "retail"
    if amenity in FOOD_DRINK_AMENITIES:
        return "food_drink"
    if amenity in HEALTH_AMENITIES or healthcare:
        return "healthcare"
    if amenity in EDUCATION_AMENITIES:
        return "education"
    if amenity in CULTURE_LEISURE_AMENITIES or tourism in CULTURE_LEISURE_TOURISM or leisure in CULTURE_LEISURE_LEISURE:
        return "culture_leisure"
    if amenity in CIVIC_AMENITIES:
        return "civic_services"
    if amenity in TRANSPORT_AMENITIES or public_transport in TRANSPORT_PUBLIC or railway in TRANSPORT_RAILWAY:
        return "transport"
    if office:
        return "office_work"
    return None


class OSMPOIHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows: list[dict[str, object]] = []

    def _add(self, osm_type: str, osm_id: int, tags, lon: float, lat: float) -> None:
        category = classify_osm_poi(tags)
        if category is None:
            return
        self.rows.append(
            {
                "osm_type": osm_type,
                "osm_id": int(osm_id),
                "poi_category": category,
                "name": tags.get("name", ""),
                "primary_tag": (
                    tags.get("shop")
                    or tags.get("amenity")
                    or tags.get("tourism")
                    or tags.get("leisure")
                    or tags.get("railway")
                    or tags.get("office")
                    or tags.get("healthcare")
                    or tags.get("public_transport")
                    or ""
                ),
                "geometry": Point(lon, lat),
            }
        )

    def node(self, node):
        if node.location.valid():
            self._add("node", node.id, node.tags, node.location.lon, node.location.lat)

    def way(self, way):
        category = classify_osm_poi(way.tags)
        if category is None:
            return
        coords = []
        for node in way.nodes:
            if node.location.valid():
                coords.append((node.location.lon, node.location.lat))
        if coords:
            lon = sum(coord[0] for coord in coords) / len(coords)
            lat = sum(coord[1] for coord in coords) / len(coords)
            self._add("way", way.id, way.tags, lon, lat)


def load_or_build_osm_pois(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if OSM_POI_CACHE.exists():
        pois = gpd.read_file(OSM_POI_CACHE, layer="osm_poi_categories_london").to_crs(grid.crs)
        log(f"loaded cached OSM POIs: {len(pois):,}")
        return pois

    if not OSM_PBF.exists():
        raise FileNotFoundError(OSM_PBF)

    log(f"extracting OSM POI categories from {OSM_PBF.name}")
    handler = OSMPOIHandler()
    handler.apply_file(str(OSM_PBF), locations=True)
    pois = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs="EPSG:4326").to_crs(grid.crs)
    grid_union = grid.geometry.union_all() if hasattr(grid.geometry, "union_all") else grid.geometry.unary_union
    pois = pois.loc[pois.geometry.within(grid_union)].drop_duplicates(subset=["osm_type", "osm_id"]).copy()

    OSM_POI_CACHE.parent.mkdir(parents=True, exist_ok=True)
    write_gpkg(pois, OSM_POI_CACHE, "osm_poi_categories_london")
    log(f"cached OSM POIs: {len(pois):,}")
    return pois


def add_poi_diversity_indicators(grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    log("calculating OSM POI density and diversity")
    pois = load_or_build_osm_pois(grid)
    joined = gpd.sjoin(
        pois[["poi_category", "geometry"]],
        grid[["cell_id", "geometry"]],
        how="inner",
        predicate="within",
    )

    total = joined.groupby("cell_id", as_index=False).size().rename(columns={"size": "poi_count"})
    by_category = (
        joined.groupby(["cell_id", "poi_category"], as_index=False)
        .size()
        .pivot(index="cell_id", columns="poi_category", values="size")
        .reindex(columns=POI_CATEGORY_ORDER, fill_value=0)
        .fillna(0)
    )
    by_category.columns = [f"poi_{category}_count" for category in by_category.columns]
    by_category = by_category.reset_index()

    out = grid.merge(total, on="cell_id", how="left").merge(by_category, on="cell_id", how="left")
    category_cols = [f"poi_{category}_count" for category in POI_CATEGORY_ORDER]
    out["poi_count"] = out["poi_count"].fillna(0).astype(int)
    out[category_cols] = out[category_cols].fillna(0).astype(int)

    counts = out[category_cols].to_numpy(dtype=float)
    totals = counts.sum(axis=1)
    proportions = np.divide(counts, totals[:, None], out=np.zeros_like(counts), where=totals[:, None] > 0)
    log_terms = np.zeros_like(proportions)
    positive = proportions > 0
    log_terms[positive] = np.log(proportions[positive])
    shannon = -(proportions * log_terms).sum(axis=1)

    out["poi_category_richness"] = (counts > 0).sum(axis=1).astype(int)
    out["poi_diversity_shannon"] = shannon
    out["poi_diversity_fixed_category_normalized"] = np.divide(
        shannon,
        np.log(len(POI_CATEGORY_ORDER)),
        out=np.zeros(len(out), dtype=float),
        where=totals > 0,
    )
    richness = out["poi_category_richness"].to_numpy(dtype=float)
    richness_log = np.zeros(len(out), dtype=float)
    richness_gt_one = richness > 1
    richness_log[richness_gt_one] = np.log(richness[richness_gt_one])
    out["poi_diversity_evenness"] = np.divide(
        shannon,
        richness_log,
        out=np.zeros(len(out), dtype=float),
        where=richness_gt_one,
    ).clip(0, 1)

    context_cols = [f"poi_{category}_count" for category in POI_CONTEXT_CATEGORY_ORDER]
    context_counts = out[context_cols].to_numpy(dtype=float)
    context_totals = context_counts.sum(axis=1)
    context_proportions = np.divide(
        context_counts,
        context_totals[:, None],
        out=np.zeros_like(context_counts),
        where=context_totals[:, None] > 0,
    )
    context_log_terms = np.zeros_like(context_proportions)
    context_positive = context_proportions > 0
    context_log_terms[context_positive] = np.log(context_proportions[context_positive])
    context_shannon = -(context_proportions * context_log_terms).sum(axis=1)
    context_richness = (context_counts > 0).sum(axis=1).astype(int)
    context_richness_log = np.zeros(len(out), dtype=float)
    context_richness_gt_one = context_richness > 1
    context_richness_log[context_richness_gt_one] = np.log(
        context_richness[context_richness_gt_one]
    )
    out["poi_context_count"] = context_totals.astype(int)
    out["poi_context_category_richness"] = context_richness
    out["poi_context_diversity_shannon"] = context_shannon
    out["poi_context_diversity_evenness"] = np.divide(
        context_shannon,
        context_richness_log,
        out=np.zeros(len(out), dtype=float),
        where=context_richness_gt_one,
    ).clip(0, 1)
    out["poi_density_km2"] = out["poi_count"] / (out["cell_area_m2"] / 1_000_000)
    return out


def build_base_table() -> gpd.GeoDataFrame:
    grid = gpd.read_file(GRID_PATH, layer="square_500m_london").to_crs(BNG)
    grid = assign_borough_context(grid)

    out = grid.copy()
    out = out.rename(columns={"pop_density_km2": "population_density_km2"})

    out["population_density_log1p"] = np.log1p(out["population_density_km2"])
    density_std = out["population_density_km2"].std()
    out["population_density_z"] = (
        (out["population_density_km2"] - out["population_density_km2"].mean()) / density_std
        if density_std and np.isfinite(density_std)
        else 0
    )
    out = add_building_coverage_ratio(out)
    out = add_street_network_indicators(out)
    out = add_block_structure_indicators(out)
    out = add_centrality_indicator(out)
    out = add_town_centre_distance_indicator(out)
    out = add_poi_diversity_indicators(out)
    out = add_green_space_area_share(out)
    out["street_intersection_density_log1p"] = np.log1p(out["street_intersection_density_km2"])
    out["mean_street_segment_length_log1p"] = np.log1p(out["mean_street_segment_length_m"])
    out["local_network_reach_800m_log1p"] = np.log1p(out["local_network_reach_800m_km"])
    out["median_block_area_log1p"] = np.log1p(out["median_block_area_m2"])
    out["distance_to_nearest_town_centre_log1p"] = np.log1p(
        out["distance_to_nearest_town_centre_km"]
    )

    keep_columns = [
        "cell_id",
        "borough",
        "inner_outer",
        "cell_area_m2",
        "population_2024",
        "population_density_km2",
        "population_density_log1p",
        "population_density_z",
        "building_footprint_area_m2",
        "building_count",
        "building_coverage_ratio",
        "street_intersection_count",
        "street_intersection_count_raw",
        "street_intersection_density_km2",
        "street_intersection_density_log1p",
        "street_intersection_density_raw_km2",
        "street_length_m_midpoint",
        "street_length_km_midpoint",
        "street_edge_count_midpoint",
        "street_length_density_km_per_km2",
        "street_connectivity_intersections_per_km",
        "mean_raw_edge_length_m",
        "topological_street_segment_count",
        "mean_street_segment_length_m",
        "mean_street_segment_length_log1p",
        "median_street_segment_length_m",
        "block_count",
        "mean_block_area_m2",
        "median_block_area_m2",
        "median_block_area_log1p",
        "block_area_total_m2",
        "mean_block_perimeter_m",
        "block_compactness_index",
        "local_network_reach_800m_km",
        "local_network_reach_800m_log1p",
        "local_network_reach_800m_nodes",
        "local_network_reach_800m_edges",
        "distance_to_charing_cross_km",
        "distance_to_nearest_town_centre_km",
        "distance_to_nearest_town_centre_log1p",
        "within_town_centre",
        "nearest_town_centre_name",
        "nearest_town_centre_borough",
        "nearest_town_centre_classification",
        "poi_count",
        "poi_density_km2",
        "poi_category_richness",
        "poi_diversity_shannon",
        "poi_diversity_evenness",
        "poi_diversity_fixed_category_normalized",
        "poi_context_count",
        "poi_context_category_richness",
        "poi_context_diversity_shannon",
        "poi_context_diversity_evenness",
        *[f"poi_{category}_count" for category in POI_CATEGORY_ORDER],
        "green_space_area_m2",
        "green_space_area_share",
        "geometry",
    ]
    return out[keep_columns].copy()


def make_summary(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    rows = []
    variables = MORPHOLOGY_VARIABLES + DIAGNOSTIC_VARIABLES
    for variable, unit in variables:
        series = gdf[variable].replace([np.inf, -np.inf], np.nan).dropna()
        rows.append(
            {
                "variable": variable,
                "unit": unit,
                "count": int(series.count()),
                "mean": series.mean(),
                "median": series.median(),
                "p25": series.quantile(0.25),
                "p75": series.quantile(0.75),
                "p95": series.quantile(0.95),
                "min": series.min(),
                "max": series.max(),
                "corr_with_all_service_completion_time": series.corr(
                    gdf.loc[series.index, "all_service_completion_time_min"]
                ),
                "corr_with_interval_score": series.corr(
                    gdf.loc[series.index, "time_interval_accessibility_5_20"]
                ),
                "corr_with_services_15min": series.corr(gdf.loc[series.index, "services_15min"]),
                "corr_with_complete_15min": series.corr(gdf.loc[series.index, "complete_15min"]),
            }
        )
    return pd.DataFrame(rows)


def write_report(gdf: gpd.GeoDataFrame, summary: pd.DataFrame) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    density = summary.loc[summary["variable"].eq("population_density_km2")].iloc[0]
    inner_outer = (
        gdf.groupby("inner_outer", dropna=False)
        .agg(
            cells=("cell_id", "count"),
            population=("population_2024", "sum"),
            median_density_km2=("population_density_km2", "median"),
            median_building_coverage=("building_coverage_ratio", "median"),
            median_intersection_density_km2=("street_intersection_density_km2", "median"),
            median_street_length_density=("street_length_density_km_per_km2", "median"),
            median_segment_length_m=("mean_street_segment_length_m", "median"),
            median_mean_block_area_m2=("mean_block_area_m2", "median"),
            median_block_compactness=("block_compactness_index", "median"),
            median_local_reach_800m_km=("local_network_reach_800m_km", "median"),
            median_distance_centre_km=("distance_to_charing_cross_km", "median"),
            median_distance_town_centre_km=("distance_to_nearest_town_centre_km", "median"),
            share_within_town_centre=("within_town_centre", "mean"),
            median_poi_density_km2=("poi_density_km2", "median"),
            median_poi_evenness=("poi_diversity_evenness", "median"),
            median_green_space_share=("green_space_area_share", "median"),
            mean_services_15min=("services_15min", "mean"),
            pop_share_complete_15min=(
                "complete_15min",
                lambda s: np.average(s, weights=gdf.loc[s.index, "population_2024"]),
            ),
        )
        .reset_index()
    )

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write("# Urban morphology indicators progress\n\n")
        f.write("This file documents the grid-level morphology variables used for the London explanatory analysis. The main model outcome is all-service completion time; correlations with 15-minute service counts below are retained only as secondary diagnostics.\n\n")
        f.write("## Current output\n\n")
        f.write(f"- Spatial table: `{OUT_PATH.relative_to(LONDON)}`\n")
        f.write(f"- CSV table: `{OUT_CSV.relative_to(LONDON)}`\n")
        f.write(f"- Variable summary: `{SUMMARY_CSV.relative_to(LONDON)}`\n\n")
        f.write("## Variable 1: population density\n\n")
        f.write(
            "Population density is used as the first baseline urban morphology proxy. "
            "It captures how strongly residents are concentrated within each 500m grid cell and provides a basic test of whether denser urban fabric is associated with stronger everyday service accessibility.\n\n"
        )
        f.write(f"- Cells: {len(gdf):,}\n")
        f.write(f"- Median density: {density['median']:,.0f} people/km2\n")
        f.write(f"- P75 density: {density['p75']:,.0f} people/km2\n")
        f.write(f"- P95 density: {density['p95']:,.0f} people/km2\n")
        f.write(f"- Correlation with `services_15min`: {density['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {density['corr_with_complete_15min']:.3f}\n\n")
        building = summary.loc[summary["variable"].eq("building_coverage_ratio")].iloc[0]
        f.write("## Variable 2: building coverage ratio\n\n")
        f.write(
            "Building coverage ratio is calculated as building-footprint area divided by grid-cell area. "
            "It is used as a compact built-form indicator. The current implementation uses OSM building footprints extracted from the Greater London PBF, so it should be treated as an open-data approximation rather than an authoritative cadastral measure.\n\n"
        )
        f.write(f"- Median building coverage: {building['median'] * 100:,.1f}%\n")
        f.write(f"- P75 building coverage: {building['p75'] * 100:,.1f}%\n")
        f.write(f"- P95 building coverage: {building['p95'] * 100:,.1f}%\n")
        f.write(f"- Correlation with `services_15min`: {building['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {building['corr_with_complete_15min']:.3f}\n\n")
        street = summary.loc[summary["variable"].eq("street_intersection_density_km2")].iloc[0]
        f.write("## Variable 3: street-intersection density\n\n")
        f.write(
            "Street-intersection density is calculated from the OSM-derived walking graph. "
            "Nodes with degree >= 3 are consolidated within 15m before aggregation to reduce duplicate OSM junction nodes. "
            "This captures walkable street-network connectivity more directly than population density.\n\n"
        )
        f.write(f"- Median intersection density: {street['median']:,.1f} intersections/km2\n")
        f.write(f"- P75 intersection density: {street['p75']:,.1f} intersections/km2\n")
        f.write(f"- P95 intersection density: {street['p95']:,.1f} intersections/km2\n")
        f.write(f"- Correlation with `services_15min`: {street['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {street['corr_with_complete_15min']:.3f}\n\n")
        street_length = summary.loc[summary["variable"].eq("street_length_density_km_per_km2")].iloc[0]
        f.write("## Variable 4: street-length density\n\n")
        f.write(
            "Street-length density sums walkable graph-edge length assigned to each grid cell by edge midpoint. "
            "It measures the amount of walkable street fabric per square kilometre.\n\n"
        )
        f.write(f"- Median street-length density: {street_length['median']:,.1f} km/km2\n")
        f.write(f"- P75 street-length density: {street_length['p75']:,.1f} km/km2\n")
        f.write(f"- P95 street-length density: {street_length['p95']:,.1f} km/km2\n")
        f.write(f"- Correlation with `services_15min`: {street_length['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {street_length['corr_with_complete_15min']:.3f}\n\n")
        segment = summary.loc[summary["variable"].eq("mean_street_segment_length_m")].iloc[0]
        f.write("## Variable 5: street-segment length / block-grain proxy\n\n")
        f.write(
            "Mean street-segment length is calculated after collapsing degree-2 OSM walking nodes into topological street segments. "
            "Shorter segments generally indicate finer-grained blocks and more frequent junctions; longer segments may indicate larger blocks or less permeable street structure. "
            "It is the main street-grain indicator; raw OSM edge length is retained only as a diagnostic.\n\n"
        )
        f.write(f"- Median mean segment length: {segment['median']:,.1f} m\n")
        f.write(f"- Correlation with `services_15min`: {segment['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {segment['corr_with_complete_15min']:.3f}\n\n")
        block_area = summary.loc[summary["variable"].eq("mean_block_area_m2")].iloc[0]
        block_compactness = summary.loc[summary["variable"].eq("block_compactness_index")].iloc[0]
        cells_with_blocks = int(gdf["block_count"].gt(0).sum())
        f.write("## Variable 6: block size and block compactness\n\n")
        f.write(
            "Block polygons are constructed by noding and polygonizing OSM street-centreline classes inside Greater London; footpaths and other non-street walking links are excluded. "
            "Very small slivers and very large region-scale polygons are filtered out before polygon-grid area intersection. "
            "`mean_block_area_m2` measures average block size, while `block_compactness_index` is 4*pi*area/perimeter^2. "
            "Because 852 cells lack valid block metrics, these variables are used only in the complete-case robustness model.\n\n"
        )
        f.write(f"- Cells with at least one block polygon: {cells_with_blocks:,}\n")
        f.write(f"- Median mean block area: {block_area['median']:,.0f} m2\n")
        f.write(f"- P75 mean block area: {block_area['p75']:,.0f} m2\n")
        f.write(f"- Correlation between mean block area and `services_15min`: {block_area['corr_with_services_15min']:.3f}\n")
        f.write(f"- Median block compactness: {block_compactness['median']:.3f}\n")
        f.write(f"- Correlation between block compactness and `services_15min`: {block_compactness['corr_with_services_15min']:.3f}\n\n")
        reach = summary.loc[summary["variable"].eq("local_network_reach_800m_km")].iloc[0]
        f.write("## Variable 7: local network reach within 800m\n\n")
        f.write(
            "Local network reach measures the total walkable network length reachable from each grid-cell origin within 800m of network distance. "
            "It is inspired by urban network analysis reach metrics and captures local route availability beyond in-cell street density.\n\n"
        )
        f.write(f"- Median local network reach: {reach['median']:,.1f} km\n")
        f.write(f"- P75 local network reach: {reach['p75']:,.1f} km\n")
        f.write(f"- Correlation with `services_15min`: {reach['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {reach['corr_with_complete_15min']:.3f}\n\n")
        connectivity = summary.loc[summary["variable"].eq("street_connectivity_intersections_per_km")].iloc[0]
        f.write("## Additional network variable: street connectivity intensity\n\n")
        f.write(
            "Street connectivity intensity divides intersection count by walkable street length. "
            "It is a compactness/connectivity measure: higher values indicate more junctions per kilometre of walking network.\n\n"
        )
        f.write(f"- Median connectivity intensity: {connectivity['median']:,.1f} intersections/km\n")
        f.write(f"- Correlation with `services_15min`: {connectivity['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {connectivity['corr_with_complete_15min']:.3f}\n\n")
        centre = summary.loc[summary["variable"].eq("distance_to_charing_cross_km")].iloc[0]
        f.write("## Control variable: distance to Charing Cross\n\n")
        f.write(
            "Distance to Charing Cross is used as a simple centre-periphery gradient. "
            "It is retained as a legacy monocentric diagnostic and is not used in the main model, which instead uses nearest GLA town-centre distance as optional polycentric context.\n\n"
        )
        f.write(f"- Median distance: {centre['median']:,.1f} km\n")
        f.write(f"- P75 distance: {centre['p75']:,.1f} km\n")
        f.write(f"- Correlation with `services_15min`: {centre['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {centre['corr_with_complete_15min']:.3f}\n\n")
        town_centre = summary.loc[summary["variable"].eq("distance_to_nearest_town_centre_km")].iloc[0]
        within_town_centre = summary.loc[summary["variable"].eq("within_town_centre")].iloc[0]
        f.write("## Polycentric context variable: distance to nearest town centre\n\n")
        f.write(
            "Distance to the nearest town centre is calculated from GLA Town Centre Boundaries. "
            "Each 500m grid-cell representative point is matched to the nearest town-centre polygon; cells inside a town-centre boundary have distance 0. "
            "This is a spatial-context control for London's polycentric structure, not a pure morphology variable.\n\n"
        )
        f.write(f"- Town centre source polygons: {gpd.read_file(TOWN_CENTRES_CACHE, layer='gla_town_centres_london').shape[0]:,}\n")
        f.write(f"- Median distance: {town_centre['median']:,.2f} km\n")
        f.write(f"- P75 distance: {town_centre['p75']:,.2f} km\n")
        f.write(f"- Share of cells inside a town-centre boundary: {within_town_centre['mean'] * 100:,.1f}%\n")
        f.write(f"- Correlation with `services_15min`: {town_centre['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {town_centre['corr_with_complete_15min']:.3f}\n\n")
        poi_density = summary.loc[summary["variable"].eq("poi_density_km2")].iloc[0]
        poi_shannon = summary.loc[summary["variable"].eq("poi_diversity_shannon")].iloc[0]
        poi_evenness = summary.loc[summary["variable"].eq("poi_diversity_evenness")].iloc[0]
        f.write("## Functional-mix variable: POI density and amenity mix\n\n")
        f.write(
            "POI density and diversity are calculated from broader OSM POIs within Greater London. "
            "POIs are grouped into retail, food/drink, healthcare, education, culture/leisure, civic services, transport and office/work categories. "
            "The full Shannon and evenness metrics describe the input mix. Model context specifications use "
            "`poi_context_diversity_shannon`, which excludes retail and healthcare because those categories overlap "
            "the food, GP and pharmacy accessibility destinations.\n\n"
        )
        f.write(f"- Median POI density: {poi_density['median']:,.1f} POIs/km2\n")
        f.write(f"- Correlation between POI density and `services_15min`: {poi_density['corr_with_services_15min']:.3f}\n")
        f.write(f"- Median POI Shannon diversity: {poi_shannon['median']:,.2f}\n")
        f.write(f"- Correlation between Shannon diversity and `services_15min`: {poi_shannon['corr_with_services_15min']:.3f}\n")
        f.write(f"- Median POI diversity evenness: {poi_evenness['median']:,.2f}\n")
        f.write(f"- Correlation between POI evenness and `services_15min`: {poi_evenness['corr_with_services_15min']:.3f}\n\n")
        green = summary.loc[summary["variable"].eq("green_space_area_share")].iloc[0]
        f.write("## Additional variable: green-space area share\n\n")
        f.write(
            "Green-space area share is calculated from OS Open Greenspace `Public Park Or Garden` site polygons intersected with each grid cell. "
            "Because green-space accessibility is also one of the outcome components, use this variable carefully: "
            "it is most suitable for service-specific models or robustness tests excluding the green-space outcome.\n\n"
        )
        f.write(f"- Median green-space share: {green['median'] * 100:,.1f}%\n")
        f.write(f"- P75 green-space share: {green['p75'] * 100:,.1f}%\n")
        f.write(f"- Correlation with `services_15min`: {green['corr_with_services_15min']:.3f}\n")
        f.write(f"- Correlation with `complete_15min`: {green['corr_with_complete_15min']:.3f}\n\n")
        f.write("## Inner/Outer context\n\n")
        f.write("| Area | Cells | Population | Density/km2 | BCR | Intersections/km2 | Street length km/km2 | Segment m | Block area m2 | Block compactness | Reach 800m km | Charing Cross km | Town centre km | In town centre | POI density/km2 | POI evenness | Green share | Mean services 15min | Pop share complete 15min |\n")
        f.write("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for _, row in inner_outer.iterrows():
            f.write(
                f"| {row['inner_outer']} | {int(row['cells']):,} | "
                f"{row['population']:,.0f} | {row['median_density_km2']:,.0f} | "
                f"{row['median_building_coverage'] * 100:,.1f}% | "
                f"{row['median_intersection_density_km2']:,.1f} | "
                f"{row['median_street_length_density']:,.1f} | "
                f"{row['median_segment_length_m']:,.1f} | "
                f"{row['median_mean_block_area_m2']:,.0f} | "
                f"{row['median_block_compactness']:.3f} | "
                f"{row['median_local_reach_800m_km']:,.1f} | "
                f"{row['median_distance_centre_km']:,.1f} | "
                f"{row['median_distance_town_centre_km']:,.2f} | "
                f"{row['share_within_town_centre'] * 100:,.1f}% | "
                f"{row['median_poi_density_km2']:,.1f} | "
                f"{row['median_poi_evenness']:,.2f} | "
                f"{row['median_green_space_share'] * 100:,.1f}% | "
                f"{row['mean_services_15min']:.2f} | {row['pop_share_complete_15min'] * 100:.1f}% |\n"
            )
        f.write("\n\n")
        f.write("## Next variable\n\n")
        f.write(
            "The core London variable set is complete. Remaining refinements are to incorporate OSM building multipolygon relations and, if comparative cities are added, harmonise the functional-mix input with a cross-city POI source.\n"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    log("building base morphology table with population density")
    morphology = build_base_table()
    summary = make_summary(morphology)

    write_gpkg(morphology, OUT_PATH, "square_500m_morphology_base")
    table = morphology.copy()
    table["centroid_x"] = table.geometry.centroid.x
    table["centroid_y"] = table.geometry.centroid.y
    table.drop(columns="geometry").to_csv(OUT_CSV, index=False)
    summary.to_csv(SUMMARY_CSV, index=False)
    write_report(morphology, summary)

    log(f"wrote {OUT_PATH}")
    log(f"wrote {OUT_CSV}")
    log(f"wrote {SUMMARY_CSV}")
    log(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
