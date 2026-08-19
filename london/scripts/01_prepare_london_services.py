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
REPORT = ROOT / "london" / "docs" / "processing_report.md"
BNG = "EPSG:27700"
WGS84 = "EPSG:4326"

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


def norm_postcode(value: object) -> str:
    if pd.isna(value):
        return ""
    return "".join(str(value).upper().split())


def write_gpkg(gdf: gpd.GeoDataFrame, path: Path, layer: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")


def load_london_boundary() -> gpd.GeoDataFrame:
    boroughs = gpd.read_file(RAW / "boundaries" / "London_Boroughs.gpkg", layer="london_boroughs")
    boroughs = boroughs.to_crs(BNG)
    london = gpd.GeoDataFrame(
        {"name": ["Greater London"], "geometry": [boroughs.geometry.union_all()]},
        crs=boroughs.crs,
    )
    write_gpkg(boroughs, OUT / "boundaries" / "london_boroughs.gpkg", "london_boroughs")
    write_gpkg(london, OUT / "boundaries" / "greater_london_boundary.gpkg", "greater_london")
    return london


def load_codepoint_for_london(london: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = london.total_bounds
    buffer = 5000
    bbox = (minx - buffer, miny - buffer, maxx + buffer, maxy + buffer)
    codepoint = gpd.read_file(
        RAW / "population" / "Data" / "codepo_gb.gpkg",
        layer="codepoint",
        bbox=bbox,
    )
    codepoint = codepoint.to_crs(BNG)
    codepoint["postcode_key"] = codepoint["postcode"].map(norm_postcode)
    return codepoint[["postcode", "postcode_key", "geometry"]].drop_duplicates("postcode_key")


def geocode_ods_csv(
    path: Path,
    codepoint: gpd.GeoDataFrame,
    london: gpd.GeoDataFrame,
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
    gdf = gdf[gdf.geometry.within(london.geometry.iloc[0])].copy()
    gdf["service_type"] = service_type
    keep = [
        "organisation_code",
        "name",
        "postcode",
        "status",
        role_column,
        "service_type",
        "geometry",
    ]
    return gdf[keep], len(df), len(active), len(eligible), len(joined)


def process_health_services(london: gpd.GeoDataFrame, codepoint: gpd.GeoDataFrame):
    gp, gp_total, gp_active, gp_eligible, gp_geocoded_extent = geocode_ods_csv(
        RAW / "health" / "nhs_gp_practices_epraccur.csv",
        codepoint,
        london,
        "gp_primary_care",
        "prescribing_role",
        "RO76",
    )
    pharmacy, ph_total, ph_active, ph_eligible, ph_geocoded_extent = geocode_ods_csv(
        RAW / "health" / "nhs_pharmacy_edispensary.csv",
        codepoint,
        london,
        "pharmacy",
        "organisation_sub_type_code",
        "RO182",
    )
    write_gpkg(gp, OUT / "services" / "gp_primary_care_london.gpkg", "gp_primary_care")
    write_gpkg(pharmacy, OUT / "services" / "pharmacy_london.gpkg", "pharmacy")
    return {
        "gp_total": gp_total,
        "gp_active_prescribing_centres": gp_active,
        "gp_role_ro76_national": gp_eligible,
        "gp_geocoded_in_codepoint_extent": gp_geocoded_extent,
        "gp_london": len(gp),
        "pharmacy_total": ph_total,
        "pharmacy_active_all_roles": ph_active,
        "pharmacy_role_ro182_national": ph_eligible,
        "pharmacy_geocoded_in_codepoint_extent": ph_geocoded_extent,
        "pharmacy_london": len(pharmacy),
    }


def process_greenspace(london: gpd.GeoDataFrame):
    gpkg = RAW / "greenspace" / "Data" / "opgrsp_gb.gpkg"
    minx, miny, maxx, maxy = london.total_bounds
    bbox = (minx, miny, maxx, maxy)
    sites = gpd.read_file(gpkg, layer="greenspace_site", bbox=bbox).to_crs(BNG)
    sites = sites[sites.intersects(london.geometry.iloc[0])].copy()
    sites["area_m2"] = sites.geometry.area
    access = gpd.read_file(gpkg, layer="access_point", bbox=bbox).to_crs(BNG)
    access = access[access.within(london.geometry.iloc[0])].copy()
    access = access[access["access_type"].fillna("").str.contains("Pedestrian")].copy()
    primary_sites = sites[sites["function"].isin(PRIMARY_GREENSPACE_FUNCTIONS)].copy()
    primary_access = access[
        access["ref_to_greenspace_site"].isin(primary_sites["id"])
    ].copy()
    write_gpkg(sites, OUT / "services" / "greenspace_sites_london.gpkg", "greenspace_sites")
    write_gpkg(access, OUT / "services" / "greenspace_access_points_london.gpkg", "greenspace_access_points")
    write_gpkg(
        primary_sites,
        OUT / "services" / "greenspace_sites_public_park_london.gpkg",
        "greenspace_sites_public_park",
    )
    write_gpkg(
        primary_access,
        OUT / "services" / "greenspace_access_points_public_park_london.gpkg",
        "greenspace_access_points_public_park",
    )
    counts = sites["function"].value_counts().head(20)
    return {
        "greenspace_sites_london": len(sites),
        "greenspace_access_points_london": len(access),
        "public_park_sites_london": len(primary_sites),
        "public_park_access_points_london": len(primary_access),
        "greenspace_function_counts": counts.to_dict(),
    }


class FoodRetailHandler(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _is_food_retail(self, tags):
        return tags.get("shop") in FOOD_SHOPS

    def _add(self, osm_type: str, osm_id: int, tags, lon: float, lat: float):
        self.rows.append(
            {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": tags.get("name", ""),
                "shop": tags.get("shop", ""),
                "geometry": Point(lon, lat),
            }
        )

    def node(self, n):
        if self._is_food_retail(n.tags) and n.location.valid():
            self._add("node", n.id, n.tags, n.location.lon, n.location.lat)

    def way(self, w):
        if not self._is_food_retail(w.tags):
            return
        coords = []
        for node in w.nodes:
            if node.location.valid():
                coords.append((node.location.lon, node.location.lat))
        if coords:
            lon = sum(c[0] for c in coords) / len(coords)
            lat = sum(c[1] for c in coords) / len(coords)
            self._add("way", w.id, w.tags, lon, lat)


def process_food_retail(london: gpd.GeoDataFrame):
    handler = FoodRetailHandler()
    handler.apply_file(str(RAW / "osm" / "greater-london-latest.osm.pbf"), locations=True)
    gdf = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs=WGS84).to_crs(BNG)
    gdf = gdf[gdf.within(london.geometry.iloc[0])].copy()
    gdf = gdf.drop_duplicates(subset=["osm_type", "osm_id"])
    write_gpkg(gdf, OUT / "services" / "food_retail_osm_london.gpkg", "food_retail")
    return {"food_retail_london": len(gdf), "food_retail_by_shop": gdf["shop"].value_counts().to_dict()}


def process_population(london: gpd.GeoDataFrame):
    lsoa = gpd.read_file(RAW / "boundaries" / "LSOA_2021_EW_BGC_V5.gpkg", layer="LSOA_2021_EW_BGC_V5")
    lsoa = lsoa.to_crs(BNG)
    lsoa_london = lsoa[lsoa.intersects(london.geometry.iloc[0])].copy()
    pop = pd.read_excel(
        RAW / "population" / "ons_lsoa_population_mid2022_2024.xlsx",
        sheet_name="Mid-2024 LSOA 2021",
        header=3,
        usecols=["LSOA 2021 Code", "LSOA 2021 Name", "Total"],
    )
    pop = pop.rename(columns={"LSOA 2021 Code": "LSOA21CD", "LSOA 2021 Name": "LSOA21NM_pop", "Total": "population_2024"})
    out = lsoa_london.merge(pop, on="LSOA21CD", how="left")
    write_gpkg(out, OUT / "population" / "lsoa_2021_london_population_2024.gpkg", "lsoa_population")
    return {
        "lsoa_london": len(out),
        "lsoa_missing_population": int(out["population_2024"].isna().sum()),
        "population_2024_sum": int(out["population_2024"].fillna(0).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    london = load_london_boundary()
    codepoint = load_codepoint_for_london(london)
    stats = {}
    stats.update({"codepoint_london_bbox": len(codepoint)})
    stats.update(process_health_services(london, codepoint))
    stats.update(process_greenspace(london))
    stats.update(process_food_retail(london))
    stats.update(process_population(london))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", encoding="utf-8") as f:
        f.write("# London processing report\n\n")
        f.write("Generated by `london/scripts/01_prepare_london_services.py`.\n\n")
        for key, value in stats.items():
            f.write(f"- `{key}`: {value}\n")
    print(REPORT)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
