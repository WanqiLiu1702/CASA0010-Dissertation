from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import osmium
import pandas as pd
from shapely.geometry import Point


RAW = ROOT / "london" / "raw_data"
OUT = ROOT / "london" / "processed_data"
REPORT = ROOT / "london" / "docs" / "buffer_service_processing_report.md"
BNG = "EPSG:27700"
WGS84 = "EPSG:4326"
BUFFER_M = 3000

ODS_COLUMNS = [
    "organisation_code",
    "name",
    "national_grouping",
    "high_level_health_geography",
    "address_1",
    "address_2",
    "address_3",
    "address_4",
    "address_5",
    "postcode",
    "open_date",
    "close_date",
    "status",
    "organisation_sub_type_code",
    "parent_organisation_code",
    "join_parent_date",
    "left_parent_date",
    "contact_telephone",
    "null_1",
    "null_2",
    "null_3",
    "amended_record_indicator",
    "null_4",
    "current_care_organisation",
    "null_5",
    "prescribing_role",
    "null_7",
]

FOOD_SHOPS = {"supermarket", "convenience", "greengrocer", "grocery"}
PRIMARY_GREENSPACE_FUNCTIONS = {"Public Park Or Garden"}
OSM_PBF_FILES = [
    RAW / "osm" / "greater-london-latest.osm.pbf",
    RAW / "osm" / "buckinghamshire-latest.osm.pbf",
    RAW / "osm" / "berkshire-latest.osm.pbf",
    RAW / "osm" / "surrey-latest.osm.pbf",
    RAW / "osm" / "kent-latest.osm.pbf",
    RAW / "osm" / "essex-latest.osm.pbf",
    RAW / "osm" / "hertfordshire-latest.osm.pbf",
]


def log(message: str) -> None:
    print(f"[01b] {message}", flush=True)


def norm_postcode(value: object) -> str:
    if pd.isna(value):
        return ""
    return "".join(str(value).upper().split())


def write_gpkg(gdf: gpd.GeoDataFrame, path: Path, layer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")


def load_london_and_buffer() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    london = gpd.read_file(
        OUT / "boundaries" / "greater_london_boundary.gpkg",
        layer="greater_london",
    ).to_crs(BNG)
    buffer = gpd.GeoDataFrame(
        {"name": ["Greater London 3km buffer"], "buffer_m": [BUFFER_M]},
        geometry=london.geometry.buffer(BUFFER_M),
        crs=BNG,
    )
    write_gpkg(buffer, OUT / "boundaries" / "greater_london_buffer_3km.gpkg", "greater_london_buffer_3km")
    return london, buffer


def load_codepoint_for_buffer(buffer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = buffer.total_bounds
    bbox = (minx, miny, maxx, maxy)
    codepoint = gpd.read_file(
        RAW / "population" / "Data" / "codepo_gb.gpkg",
        layer="codepoint",
        bbox=bbox,
    ).to_crs(BNG)
    codepoint["postcode_key"] = codepoint["postcode"].map(norm_postcode)
    return codepoint[["postcode", "postcode_key", "geometry"]].drop_duplicates("postcode_key")


def geocode_ods_csv(
    path: Path,
    codepoint: gpd.GeoDataFrame,
    buffer: gpd.GeoDataFrame,
    service_type: str,
    role_column: str,
    required_role: str,
):
    df = pd.read_csv(path, header=None, names=ODS_COLUMNS, dtype=str, quoting=csv.QUOTE_MINIMAL)
    df["postcode_key"] = df["postcode"].map(norm_postcode)
    df["status"] = df["status"].fillna("")
    active = df[df["status"].str.upper().eq("ACTIVE")].copy()
    eligible = active[
        active[role_column]
        .fillna("")
        .str.split("|")
        .map(lambda roles: required_role in roles)
    ].copy()
    joined = eligible.merge(codepoint, on="postcode_key", how="inner", suffixes=("", "_cp"))
    gdf = gpd.GeoDataFrame(joined.copy(), geometry="geometry", crs=BNG)
    gdf = gdf[gdf.geometry.within(buffer.geometry.iloc[0])].copy()
    gdf["service_type"] = service_type
    keep = ["organisation_code", "name", "postcode", "status", role_column, "service_type", "geometry"]
    return gdf[keep], len(df), len(active), len(eligible), len(joined)


def process_health_services(codepoint: gpd.GeoDataFrame, buffer: gpd.GeoDataFrame):
    gp, gp_total, gp_active, gp_eligible, gp_geocoded_extent = geocode_ods_csv(
        RAW / "health" / "nhs_gp_practices_epraccur.csv",
        codepoint,
        buffer,
        "gp_primary_care",
        "prescribing_role",
        "RO76",
    )
    pharmacy, ph_total, ph_active, ph_eligible, ph_geocoded_extent = geocode_ods_csv(
        RAW / "health" / "nhs_pharmacy_edispensary.csv",
        codepoint,
        buffer,
        "pharmacy",
        "organisation_sub_type_code",
        "RO182",
    )
    write_gpkg(gp, OUT / "services_buffer_3km" / "gp_primary_care_london_buffer_3km.gpkg", "gp_primary_care_buffer_3km")
    write_gpkg(pharmacy, OUT / "services_buffer_3km" / "pharmacy_london_buffer_3km.gpkg", "pharmacy_buffer_3km")
    return {
        "gp_total": gp_total,
        "gp_active_prescribing_centres": gp_active,
        "gp_role_ro76_national": gp_eligible,
        "gp_geocoded_in_codepoint_extent": gp_geocoded_extent,
        "gp_buffer_3km": len(gp),
        "pharmacy_total": ph_total,
        "pharmacy_active_all_roles": ph_active,
        "pharmacy_role_ro182_national": ph_eligible,
        "pharmacy_geocoded_in_codepoint_extent": ph_geocoded_extent,
        "pharmacy_buffer_3km": len(pharmacy),
    }


def process_greenspace(buffer: gpd.GeoDataFrame):
    gpkg = RAW / "greenspace" / "Data" / "opgrsp_gb.gpkg"
    bbox = tuple(buffer.total_bounds)
    sites = gpd.read_file(gpkg, layer="greenspace_site", bbox=bbox).to_crs(BNG)
    sites = sites[sites.intersects(buffer.geometry.iloc[0])].copy()
    sites["area_m2"] = sites.geometry.area
    access = gpd.read_file(gpkg, layer="access_point", bbox=bbox).to_crs(BNG)
    access = access[access.within(buffer.geometry.iloc[0])].copy()
    access = access[access["access_type"].fillna("").str.contains("Pedestrian")].copy()
    primary_sites = sites[sites["function"].isin(PRIMARY_GREENSPACE_FUNCTIONS)].copy()
    primary_access = access[
        access["ref_to_greenspace_site"].isin(primary_sites["id"])
    ].copy()
    write_gpkg(sites, OUT / "services_buffer_3km" / "greenspace_sites_london_buffer_3km.gpkg", "greenspace_sites_buffer_3km")
    write_gpkg(
        access,
        OUT / "services_buffer_3km" / "greenspace_access_points_london_buffer_3km.gpkg",
        "greenspace_access_points_buffer_3km",
    )
    write_gpkg(
        primary_sites,
        OUT / "services_buffer_3km" / "greenspace_sites_public_park_london_buffer_3km.gpkg",
        "greenspace_sites_public_park_buffer_3km",
    )
    write_gpkg(
        primary_access,
        OUT / "services_buffer_3km" / "greenspace_access_points_public_park_london_buffer_3km.gpkg",
        "greenspace_access_points_public_park_buffer_3km",
    )
    return {
        "greenspace_sites_buffer_3km": len(sites),
        "greenspace_access_points_buffer_3km": len(access),
        "public_park_sites_buffer_3km": len(primary_sites),
        "public_park_access_points_buffer_3km": len(primary_access),
        "greenspace_function_counts_buffer_3km": sites["function"].value_counts().head(20).to_dict(),
    }


class FoodRetailHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _is_food_retail(self, tags) -> bool:
        return tags.get("shop") in FOOD_SHOPS

    def _add(self, osm_type: str, osm_id: int, tags, lon: float, lat: float, source_pbf: str) -> None:
        self.rows.append(
            {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": tags.get("name", ""),
                "shop": tags.get("shop", ""),
                "source_pbf": source_pbf,
                "geometry": Point(lon, lat),
            }
        )

    def node(self, node):
        if self._is_food_retail(node.tags) and node.location.valid():
            self._add("node", node.id, node.tags, node.location.lon, node.location.lat, Path(self.current_file).name)

    def way(self, way):
        if not self._is_food_retail(way.tags):
            return
        coords = []
        for node in way.nodes:
            if node.location.valid():
                coords.append((node.location.lon, node.location.lat))
        if coords:
            lon = sum(c[0] for c in coords) / len(coords)
            lat = sum(c[1] for c in coords) / len(coords)
            self._add("way", way.id, way.tags, lon, lat, Path(self.current_file).name)


def process_food_retail(buffer: gpd.GeoDataFrame):
    handler = FoodRetailHandler()
    for pbf in OSM_PBF_FILES:
        if not pbf.exists():
            raise FileNotFoundError(pbf)
        handler.current_file = str(pbf)
        log(f"reading food retail from {pbf.name}")
        handler.apply_file(str(pbf), locations=True)

    gdf = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs=WGS84).to_crs(BNG)
    gdf = gdf[gdf.geometry.within(buffer.geometry.iloc[0])].copy()
    gdf = gdf.drop_duplicates(subset=["osm_type", "osm_id"])
    write_gpkg(gdf, OUT / "services_buffer_3km" / "food_retail_osm_london_buffer_3km.gpkg", "food_retail_buffer_3km")
    return {
        "food_retail_buffer_3km": len(gdf),
        "food_retail_by_shop_buffer_3km": gdf["shop"].value_counts().to_dict(),
    }


def main() -> None:
    london, buffer = load_london_and_buffer()
    codepoint = load_codepoint_for_buffer(buffer)
    stats = {
        "buffer_m": BUFFER_M,
        "codepoint_buffer_bbox": len(codepoint),
        "london_area_km2": float(london.geometry.area.iloc[0] / 1_000_000),
        "buffer_area_km2": float(buffer.geometry.area.iloc[0] / 1_000_000),
    }
    stats.update(process_health_services(codepoint, buffer))
    stats.update(process_greenspace(buffer))
    stats.update(process_food_retail(buffer))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as f:
        f.write("# London 3km-buffer service processing report\n\n")
        f.write("Generated by `london/scripts/01b_prepare_london_buffer_services.py`.\n\n")
        for key, value in stats.items():
            f.write(f"- `{key}`: {value}\n")
    print(REPORT)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
