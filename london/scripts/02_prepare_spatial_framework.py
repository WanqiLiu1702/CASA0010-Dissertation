from __future__ import annotations

import gzip
import json
import math
import pickle
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmium
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep


ROOT = Path(__file__).resolve().parents[2]
LONDON = ROOT / "london"
RAW = LONDON / "raw_data"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"

BNG = "EPSG:27700"
WGS84 = "EPSG:4326"
SQUARE_SIZE_M = 500.0
BUFFER_M = 3000.0
WALK_SPEED_M_PER_MIN = 80.0

GRAPH_PATH = PROCESSED / "network" / "london_walk_graph_buffer_3km.pkl.gz"
GRID_PATH = PROCESSED / "grid" / "square_500m_london.gpkg"
NODE_PATH = PROCESSED / "network" / "london_walk_nodes_buffer_3km.gpkg"
QA_PATH = OUTPUTS / "metadata" / "spatial_framework.json"

OSM_PBF_FILES = [
    RAW / "osm" / "greater-london-latest.osm.pbf",
    RAW / "osm" / "buckinghamshire-latest.osm.pbf",
    RAW / "osm" / "berkshire-latest.osm.pbf",
    RAW / "osm" / "surrey-latest.osm.pbf",
    RAW / "osm" / "kent-latest.osm.pbf",
    RAW / "osm" / "essex-latest.osm.pbf",
    RAW / "osm" / "hertfordshire-latest.osm.pbf",
]

NON_WALKABLE_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "raceway",
    "proposed",
    "construction",
    "bus_guideway",
    "escape",
}
WALKABLE_HIGHWAYS = {
    "bridleway",
    "corridor",
    "crossing",
    "cycleway",
    "footway",
    "living_street",
    "path",
    "pedestrian",
    "platform",
    "primary",
    "primary_link",
    "residential",
    "road",
    "secondary",
    "secondary_link",
    "service",
    "steps",
    "tertiary",
    "tertiary_link",
    "track",
    "trunk",
    "trunk_link",
    "unclassified",
}
NO_ACCESS_VALUES = {"no", "private", "customers", "permit"}


def log(message: str) -> None:
    print(f"[02] {message}", flush=True)


def write_gpkg(gdf: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")


def build_square_grid(london: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    boundary = london.geometry.iloc[0]
    minx, miny, maxx, maxy = london.total_bounds
    polygons: list[Polygon] = []
    x0 = math.floor(minx / SQUARE_SIZE_M) * SQUARE_SIZE_M
    y0 = math.floor(miny / SQUARE_SIZE_M) * SQUARE_SIZE_M
    x = x0
    while x <= maxx:
        y = y0
        while y <= maxy:
            square = Polygon(
                [
                    (x, y),
                    (x + SQUARE_SIZE_M, y),
                    (x + SQUARE_SIZE_M, y + SQUARE_SIZE_M),
                    (x, y + SQUARE_SIZE_M),
                ]
            )
            if square.intersects(boundary):
                clipped = square.intersection(boundary)
                if not clipped.is_empty and clipped.area > 1:
                    polygons.append(clipped)
            y += SQUARE_SIZE_M
        x += SQUARE_SIZE_M
    grid = gpd.GeoDataFrame(
        {"cell_id": [f"sq500_{i:05d}" for i in range(1, len(polygons) + 1)]},
        geometry=polygons,
        crs=BNG,
    )
    grid["cell_area_m2"] = grid.geometry.area
    return grid


def allocate_population(
    grid: gpd.GeoDataFrame, london: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    lsoa = gpd.read_file(
        PROCESSED / "population" / "lsoa_2021_london_population_2024.gpkg",
        layer="lsoa_population",
    ).to_crs(BNG)
    lsoa = lsoa[lsoa.intersects(london.geometry.iloc[0])].copy()
    lsoa["lsoa_area_m2"] = lsoa.geometry.area
    lsoa["population_2024"] = pd.to_numeric(
        lsoa["population_2024"], errors="coerce"
    ).fillna(0)
    intersections = gpd.overlay(
        grid[["cell_id", "geometry"]],
        lsoa[["LSOA21CD", "population_2024", "lsoa_area_m2", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    intersections["population_allocated"] = (
        intersections["population_2024"]
        * intersections.geometry.area
        / intersections["lsoa_area_m2"]
    )
    population = (
        intersections.groupby("cell_id", as_index=False)["population_allocated"]
        .sum()
        .rename(columns={"population_allocated": "population_2024"})
    )
    output = grid.merge(population, on="cell_id", how="left")
    output["population_2024"] = output["population_2024"].fillna(0)
    output["pop_density_km2"] = output["population_2024"] / (
        output["cell_area_m2"] / 1_000_000
    )
    return output


def is_walkable_way(tags) -> bool:
    highway = tags.get("highway")
    if not highway or highway in NON_WALKABLE_HIGHWAYS:
        return False
    if highway not in WALKABLE_HIGHWAYS:
        return False
    if tags.get("access") in NO_ACCESS_VALUES or tags.get("foot") in NO_ACCESS_VALUES:
        return False
    if tags.get("service") in {"driveway", "parking_aisle", "private"}:
        return False
    return True


class WalkGraphHandler(osmium.SimpleHandler):
    def __init__(self, buffer_geometry):
        super().__init__()
        self.graph = nx.Graph()
        self.node_xy: dict[int, tuple[float, float]] = {}
        self.transformer = Transformer.from_crs(WGS84, BNG, always_xy=True)
        self.prepared_buffer = prep(buffer_geometry)
        self.buffer_bounds = buffer_geometry.bounds
        self.ways_seen = 0
        self.walkable_ways = 0
        self.segments_seen = 0
        self.segments_kept = 0

    def _intersects_buffer(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        minx, miny, maxx, maxy = self.buffer_bounds
        if max(x1, x2) < minx or min(x1, x2) > maxx:
            return False
        if max(y1, y2) < miny or min(y1, y2) > maxy:
            return False
        return self.prepared_buffer.intersects(LineString([(x1, y1), (x2, y2)]))

    def way(self, way):
        self.ways_seen += 1
        if not is_walkable_way(way.tags):
            return
        nodes: list[tuple[int, float, float]] = []
        for node in way.nodes:
            try:
                if node.location.valid():
                    x, y = self.transformer.transform(
                        node.location.lon, node.location.lat
                    )
                    nodes.append((int(node.ref), x, y))
            except osmium.InvalidLocationError:
                continue
        if len(nodes) < 2:
            return
        way_kept = False
        for left, right in zip(nodes[:-1], nodes[1:]):
            u, x1, y1 = left
            v, x2, y2 = right
            if u == v:
                continue
            self.segments_seen += 1
            if not self._intersects_buffer(x1, y1, x2, y2):
                continue
            length_m = math.hypot(x2 - x1, y2 - y1)
            if not np.isfinite(length_m) or length_m <= 0:
                continue
            self.node_xy[u] = (x1, y1)
            self.node_xy[v] = (x2, y2)
            current = self.graph.get_edge_data(u, v)
            if current is None or length_m < current["length_m"]:
                self.graph.add_edge(u, v, length_m=float(length_m))
            self.segments_kept += 1
            way_kept = True
        if way_kept:
            self.walkable_ways += 1


def build_walk_graph(buffer_geometry):
    if GRAPH_PATH.exists():
        with gzip.open(GRAPH_PATH, "rb") as stream:
            payload = pickle.load(stream)
        return payload["graph"], payload["node_xy"], payload["network_stats"]
    handler = WalkGraphHandler(buffer_geometry)
    for pbf in OSM_PBF_FILES:
        if not pbf.exists():
            raise FileNotFoundError(pbf)
        log(f"reading {pbf.name}")
        handler.apply_file(str(pbf), locations=True)
    raw_nodes = handler.graph.number_of_nodes()
    raw_edges = handler.graph.number_of_edges()
    largest = max(nx.connected_components(handler.graph), key=len)
    graph = handler.graph.subgraph(largest).copy()
    node_xy = {node: handler.node_xy[node] for node in graph.nodes}
    stats = {
        "osm_ways_seen": handler.ways_seen,
        "osm_walkable_ways": handler.walkable_ways,
        "osm_walkable_segments": handler.segments_seen,
        "osm_walkable_segments_kept_in_buffer": handler.segments_kept,
        "raw_walk_nodes": raw_nodes,
        "raw_walk_edges": raw_edges,
        "largest_component_nodes": graph.number_of_nodes(),
        "largest_component_edges": graph.number_of_edges(),
        "network_buffer_m": int(BUFFER_M),
    }
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(GRAPH_PATH, "wb") as stream:
        pickle.dump(
            {
                "graph": graph,
                "node_xy": node_xy,
                "crs": BNG,
                "walk_speed_m_per_min": WALK_SPEED_M_PER_MIN,
                "network_stats": stats,
            },
            stream,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return graph, node_xy, stats


def snap_grid(
    grid: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    origins = gpd.GeoDataFrame(
        {"cell_id": grid["cell_id"].to_numpy()},
        geometry=grid.geometry.representative_point(),
        crs=grid.crs,
    )
    origins["_order"] = np.arange(len(origins))
    joined = gpd.sjoin_nearest(
        origins,
        nodes[["node_id", "geometry"]],
        how="left",
        distance_col="snap_dist_m",
    )
    joined = joined.sort_values(["_order", "snap_dist_m"]).drop_duplicates("_order")
    joined = joined.sort_values("_order")
    output = grid.copy()
    output["nearest_node"] = joined["node_id"].astype("Int64").to_numpy()
    output["snap_dist_m"] = joined["snap_dist_m"].to_numpy()
    return output


def main() -> None:
    start = time.perf_counter()
    london = gpd.read_file(
        PROCESSED / "boundaries" / "greater_london_boundary.gpkg",
        layer="greater_london",
    ).to_crs(BNG)
    buffer = gpd.read_file(
        PROCESSED / "boundaries" / "greater_london_buffer_3km.gpkg",
        layer="greater_london_buffer_3km",
    ).to_crs(BNG)
    grid = allocate_population(build_square_grid(london), london)
    graph, node_xy, stats = build_walk_graph(buffer.geometry.iloc[0])
    nodes = gpd.GeoDataFrame(
        {"node_id": list(node_xy)},
        geometry=[Point(node_xy[node]) for node in node_xy],
        crs=BNG,
    )
    grid = snap_grid(grid, nodes)
    if len(grid) != 6_672 or grid["cell_id"].nunique() != 6_672:
        raise RuntimeError("Expected 6,672 unique London grid cells")
    write_gpkg(grid, GRID_PATH, "square_500m_london")
    write_gpkg(nodes, NODE_PATH, "walk_nodes")
    QA_PATH.parent.mkdir(parents=True, exist_ok=True)
    QA_PATH.write_text(
        json.dumps(
            {
                "grid_cells": len(grid),
                "allocated_population": float(grid["population_2024"].sum()),
                "median_origin_snap_m": float(grid["snap_dist_m"].median()),
                "p95_origin_snap_m": float(grid["snap_dist_m"].quantile(0.95)),
                **stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"completed spatial framework in {time.perf_counter() - start:,.1f}s")


if __name__ == "__main__":
    main()
