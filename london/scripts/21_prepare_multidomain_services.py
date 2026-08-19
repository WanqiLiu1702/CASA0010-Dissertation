from __future__ import annotations

import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import osmium
import pandas as pd
from shapely.geometry import Point, Polygon


LONDON = ROOT / "london"
RAW = LONDON / "raw_data"
PROCESSED = LONDON / "processed_data"
OUTPUTS = LONDON / "outputs"
DOCS = LONDON / "docs"

BNG = "EPSG:27700"
WGS84 = "EPSG:4326"
MAIN_SCOPE = "main_9_domain"
SUPPLEMENT_SCOPE = "population_specific_supplement"

BUFFER_PATH = PROCESSED / "boundaries" / "greater_london_buffer_3km.gpkg"
CODEPOINT_PATH = RAW / "population" / "Data" / "codepo_gb.gpkg"
OUT_DIR = PROCESSED / "multidomain" / "services_buffer_3km"
INVENTORY_PATH = OUTPUTS / "tables" / "multidomain" / "facility_layer_inventory.csv"
REPORT_PATH = DOCS / "multidomain_service_inventory.md"

GIAS_PATH = RAW / "education" / "gias_establishments_2026-08-08.zip"
OFSTED_PATH = RAW / "education" / "ofsted_childcare_providers_2026-06-30.csv"
NAPTAN_PATH = RAW / "transport" / "naptan_490_910_940_2026-08-09.csv"

OSM_PBF_FILES = [
    RAW / "osm" / "greater-london-latest.osm.pbf",
    RAW / "osm" / "buckinghamshire-latest.osm.pbf",
    RAW / "osm" / "berkshire-latest.osm.pbf",
    RAW / "osm" / "surrey-latest.osm.pbf",
    RAW / "osm" / "kent-latest.osm.pbf",
    RAW / "osm" / "essex-latest.osm.pbf",
    RAW / "osm" / "hertfordshire-latest.osm.pbf",
]

MAIN_LAYER_DOMAIN = {
    "food_retail": "shopping_supply",
    "dining_social": "dining_social",
    "gp_primary_care": "basic_healthcare",
    "pharmacy": "basic_healthcare",
    "primary_school": "education_learning",
    "early_years": "education_learning",
    "public_park": "green_public_space",
    "leisure_centre": "sports_recreation",
    "play_sports_ground": "sports_recreation",
    "library": "culture_community",
    "community_culture": "culture_community",
    "daily_public_services": "daily_public_services",
    "public_transport": "public_transport",
}

SUPPLEMENT_LAYER_DOMAIN = {"senior_care": "senior_care"}

LAYER_SOURCE = {
    "food_retail": ("OpenStreetMap", "2026-05-31", "supermarket, convenience, grocery and greengrocer shops"),
    "dining_social": ("OpenStreetMap", "2026-05-31", "restaurants, cafes and bakeries"),
    "gp_primary_care": ("NHS Organisation Data Service", "2026-05-31", "active organisations with prescribing role RO76"),
    "pharmacy": ("NHS Organisation Data Service", "2026-05-31", "active organisations with subtype RO182"),
    "primary_school": ("Department for Education GIAS", "2026-08-08", "open establishments with primary phase"),
    "early_years": ("Ofsted childcare provider data", "2026-06-30", "active non-domestic providers on the Early Years Register, excluding out-of-school-only care"),
    "public_park": ("OS Open Greenspace", "2026-05-31", "pedestrian access points to Public Park Or Garden sites"),
    "leisure_centre": ("OpenStreetMap", "2026-05-31", "sports, fitness and swimming centres"),
    "play_sports_ground": ("OpenStreetMap", "2026-05-31", "publicly accessible pitches, playgrounds and tracks"),
    "library": ("OpenStreetMap", "2026-05-31", "public library POIs"),
    "community_culture": ("OpenStreetMap", "2026-05-31", "community, social, arts, theatre, cinema, gallery and museum POIs"),
    "daily_public_services": ("OpenStreetMap", "2026-05-31", "post offices, banks/ATMs, public toilets, laundry and household-repair services"),
    "public_transport": ("DfT NaPTAN", "2026-08-09", "active London bus, rail, Underground, metro and tram access nodes"),
    "senior_care": ("Care Quality Commission", "2026-08-05", "residential or nursing locations serving adults over 65 or people with dementia"),
}

OSM_LAYERS = {
    "dining_social",
    "leisure_centre",
    "play_sports_ground",
    "library",
    "community_culture",
    "daily_public_services",
}

DINING_AMENITIES = {"restaurant", "cafe"}
LEISURE_CENTRE_VALUES = {"sports_centre", "fitness_centre", "swimming_pool"}
PLAY_SPORT_VALUES = {"pitch", "playground", "track"}
COMMUNITY_AMENITIES = {
    "arts_centre",
    "cinema",
    "community_centre",
    "events_venue",
    "social_centre",
    "theatre",
}
COMMUNITY_TOURISM = {"gallery", "museum"}
PUBLIC_SERVICE_AMENITIES = {"post_office", "bank", "atm", "toilets"}
PUBLIC_SERVICE_SHOPS = {
    "laundry",
    "dry_cleaning",
    "tailor",
    "shoe_repair",
    "key_cutter",
    "copyshop",
    "electronics_repair",
    "bicycle_repair",
    "repair",
}
NO_ACCESS = {"no", "private"}
INACTIVE_FLAGS = {"disused", "abandoned", "demolished", "construction", "proposed"}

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


def log(message: str) -> None:
    print(f"[21] {message}", flush=True)


def norm_postcode(value: object) -> str:
    if pd.isna(value):
        return ""
    return "".join(str(value).upper().split())


def write_gpkg(gdf: gpd.GeoDataFrame, layer_name: str) -> Path:
    path = OUT_DIR / f"{layer_name}.gpkg"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer_name, driver="GPKG")
    return path


def load_buffer() -> gpd.GeoDataFrame:
    if not BUFFER_PATH.exists():
        raise FileNotFoundError(BUFFER_PATH)
    return gpd.read_file(BUFFER_PATH, layer="greater_london_buffer_3km").to_crs(BNG)


def load_codepoint(buffer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    codepoint = gpd.read_file(CODEPOINT_PATH, layer="codepoint", bbox=tuple(buffer.total_bounds)).to_crs(BNG)
    codepoint["postcode_key"] = codepoint["postcode"].map(norm_postcode)
    return codepoint[["postcode_key", "geometry"]].drop_duplicates("postcode_key")


def standardize_layer(
    gdf: gpd.GeoDataFrame,
    layer_name: str,
    facility_id: pd.Series,
    name: pd.Series,
    primary_tag: pd.Series,
    source_record: pd.Series | None = None,
    source_file: pd.Series | None = None,
) -> gpd.GeoDataFrame:
    scope = MAIN_SCOPE if layer_name in MAIN_LAYER_DOMAIN else SUPPLEMENT_SCOPE
    domain = (
        MAIN_LAYER_DOMAIN[layer_name]
        if layer_name in MAIN_LAYER_DOMAIN
        else SUPPLEMENT_LAYER_DOMAIN[layer_name]
    )
    source, source_date, _ = LAYER_SOURCE[layer_name]
    out = gpd.GeoDataFrame(
        {
            "facility_id": facility_id.astype(str).to_numpy(),
            "facility_layer": layer_name,
            "domain": domain,
            "analysis_scope": scope,
            "name": name.fillna("").astype(str).to_numpy(),
            "primary_tag": primary_tag.fillna("").astype(str).to_numpy(),
            "source_dataset": source,
            "source_date": source_date,
            "source_record": (
                source_record.fillna("").astype(str).to_numpy()
                if source_record is not None
                else facility_id.fillna("").astype(str).to_numpy()
            ),
            "source_file": (
                source_file.fillna("").astype(str).to_numpy()
                if source_file is not None
                else ""
            ),
        },
        geometry=gdf.geometry.to_numpy(),
        crs=gdf.crs,
    ).to_crs(BNG)
    out = out.loc[out.geometry.notna() & ~out.geometry.is_empty].copy()
    return out


def load_core_layers() -> dict[str, gpd.GeoDataFrame]:
    layers: dict[str, gpd.GeoDataFrame] = {}

    food = gpd.read_file(
        PROCESSED / "services_buffer_3km" / "food_retail_osm_london_buffer_3km.gpkg",
        layer="food_retail_buffer_3km",
    ).to_crs(BNG)
    food_id = food["osm_type"].astype(str) + ":" + food["osm_id"].astype(str)
    layers["food_retail"] = standardize_layer(
        food,
        "food_retail",
        food_id,
        food["name"],
        food["shop"],
        source_file=food.get("source_pbf", pd.Series("", index=food.index)),
    )

    gp = gpd.read_file(
        PROCESSED / "services_buffer_3km" / "gp_primary_care_london_buffer_3km.gpkg",
        layer="gp_primary_care_buffer_3km",
    ).to_crs(BNG)
    layers["gp_primary_care"] = standardize_layer(
        gp,
        "gp_primary_care",
        gp["organisation_code"],
        gp["name"],
        gp["prescribing_role"],
    )

    pharmacy = gpd.read_file(
        PROCESSED / "services_buffer_3km" / "pharmacy_london_buffer_3km.gpkg",
        layer="pharmacy_buffer_3km",
    ).to_crs(BNG)
    layers["pharmacy"] = standardize_layer(
        pharmacy,
        "pharmacy",
        pharmacy["organisation_code"],
        pharmacy["name"],
        pharmacy["organisation_sub_type_code"],
    )

    park = gpd.read_file(
        PROCESSED
        / "services_buffer_3km"
        / "greenspace_access_points_public_park_london_buffer_3km.gpkg",
        layer="greenspace_access_points_public_park_buffer_3km",
    ).to_crs(BNG)
    park_id = park["ref_to_greenspace_site"].astype(str) + ":" + park.index.astype(str)
    layers["public_park"] = standardize_layer(
        park,
        "public_park",
        park_id,
        pd.Series("", index=park.index),
        park["access_type"],
        park["ref_to_greenspace_site"],
    )
    return layers


def classify_osm(tags) -> dict[str, str]:
    if tags.get("access") in NO_ACCESS or tags.get("operator:type") == "private":
        return {}
    if any(tags.get(key) for key in INACTIVE_FLAGS):
        return {}
    if any(
        str(tag.k).startswith(("disused:", "abandoned:", "demolished:", "construction:"))
        for tag in tags
    ):
        return {}

    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    leisure = tags.get("leisure", "")
    tourism = tags.get("tourism", "")
    layers: dict[str, str] = {}

    if amenity in DINING_AMENITIES:
        layers["dining_social"] = amenity
    elif shop == "bakery":
        layers["dining_social"] = shop
    if leisure in LEISURE_CENTRE_VALUES:
        layers["leisure_centre"] = leisure
    elif amenity == "leisure_centre":
        layers["leisure_centre"] = amenity
    if leisure in PLAY_SPORT_VALUES:
        layers["play_sports_ground"] = leisure
    if amenity == "library":
        layers["library"] = amenity
    if amenity in COMMUNITY_AMENITIES:
        layers["community_culture"] = amenity
    elif tourism in COMMUNITY_TOURISM:
        layers["community_culture"] = tourism
    if amenity in PUBLIC_SERVICE_AMENITIES:
        layers["daily_public_services"] = amenity
    elif shop in PUBLIC_SERVICE_SHOPS:
        layers["daily_public_services"] = shop
    return layers


class MultidomainPOIHandler(osmium.SimpleHandler):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, object]] = []
        self.source_pbf = ""

    def _add(
        self,
        osm_type: str,
        osm_id: int,
        tags,
        point: Point,
        matches: dict[str, str],
    ) -> None:
        for layer_name, primary_tag in matches.items():
            self.rows.append(
                {
                    "osm_type": osm_type,
                    "osm_id": int(osm_id),
                    "facility_layer": layer_name,
                    "name": tags.get("name", ""),
                    "primary_tag": primary_tag,
                    "source_pbf": self.source_pbf,
                    "geometry": point,
                }
            )

    def node(self, node) -> None:
        matches = classify_osm(node.tags)
        if node.location.valid() and matches:
            self._add(
                "node",
                node.id,
                node.tags,
                Point(node.location.lon, node.location.lat),
                matches,
            )

    def way(self, way) -> None:
        matches = classify_osm(way.tags)
        if not matches:
            return
        coordinates = [
            (node.location.lon, node.location.lat)
            for node in way.nodes
            if node.location.valid()
        ]
        if not coordinates:
            return
        if len(coordinates) >= 4 and coordinates[0] == coordinates[-1]:
            try:
                point = Polygon(coordinates).representative_point()
            except Exception:
                point = Point(
                    sum(x for x, _ in coordinates) / len(coordinates),
                    sum(y for _, y in coordinates) / len(coordinates),
                )
        else:
            point = Point(
                sum(x for x, _ in coordinates) / len(coordinates),
                sum(y for _, y in coordinates) / len(coordinates),
            )
        self._add("way", way.id, way.tags, point, matches)


def build_osm_layers(buffer: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    handler = MultidomainPOIHandler()
    for pbf in OSM_PBF_FILES:
        if not pbf.exists():
            raise FileNotFoundError(pbf)
        handler.source_pbf = pbf.name
        log(f"extracting multidomain POIs from {pbf.name}")
        handler.apply_file(str(pbf), locations=True)

    points = gpd.GeoDataFrame(handler.rows, geometry="geometry", crs=WGS84).to_crs(BNG)
    points = points.loc[points.geometry.within(buffer.geometry.iloc[0])].copy()
    points = points.drop_duplicates(["facility_layer", "osm_type", "osm_id"])
    layers: dict[str, gpd.GeoDataFrame] = {}
    for layer_name in sorted(OSM_LAYERS):
        subset = points.loc[points["facility_layer"].eq(layer_name)].copy()
        facility_id = subset["osm_type"].astype(str) + ":" + subset["osm_id"].astype(str)
        layers[layer_name] = standardize_layer(
            subset,
            layer_name,
            facility_id,
            subset["name"],
            subset["primary_tag"],
            source_file=subset["source_pbf"],
        )
    return layers


def load_gias_primary_schools(buffer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not GIAS_PATH.exists():
        raise FileNotFoundError(GIAS_PATH)
    with zipfile.ZipFile(GIAS_PATH) as archive:
        csv_name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(csv_name) as handle:
            schools = pd.read_csv(handle, encoding="cp1252", low_memory=False)
    schools = schools.loc[
        schools["EstablishmentStatus (name)"].eq("Open")
        & schools["PhaseOfEducation (name)"].eq("Primary")
    ].copy()
    schools["Easting"] = pd.to_numeric(schools["Easting"], errors="coerce")
    schools["Northing"] = pd.to_numeric(schools["Northing"], errors="coerce")
    schools = schools.dropna(subset=["Easting", "Northing", "URN"])
    gdf = gpd.GeoDataFrame(
        schools,
        geometry=gpd.points_from_xy(schools["Easting"], schools["Northing"]),
        crs=BNG,
    )
    gdf = gdf.loc[gdf.geometry.within(buffer.geometry.iloc[0])].copy()
    return standardize_layer(
        gdf,
        "primary_school",
        gdf["URN"],
        gdf["EstablishmentName"],
        gdf["TypeOfEstablishment (name)"],
        gdf["URN"],
    )


def geocode_postcode_table(
    table: pd.DataFrame,
    postcode_column: str,
    codepoint: gpd.GeoDataFrame,
    buffer: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    table = table.copy()
    table["postcode_key"] = table[postcode_column].map(norm_postcode)
    joined = table.merge(codepoint, on="postcode_key", how="inner", validate="many_to_one")
    gdf = gpd.GeoDataFrame(joined, geometry="geometry", crs=BNG)
    return gdf.loc[gdf.geometry.within(buffer.geometry.iloc[0])].copy()


def load_ofsted_early_years(codepoint: gpd.GeoDataFrame, buffer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not OFSTED_PATH.exists():
        raise FileNotFoundError(OFSTED_PATH)
    providers = pd.read_csv(OFSTED_PATH, header=2, encoding="utf-8-sig", low_memory=False)
    providers = providers.loc[
        providers["Provider status"].eq("Active")
        & providers["Provider type"].eq("Childcare on non-domestic premises")
        & providers["Provider Early Years Register flag"].eq("Y")
        & ~providers["Provider subtype"].fillna("").eq("Out-of-school day care")
    ].copy()
    gdf = geocode_postcode_table(providers, "Provider postcode", codepoint, buffer)
    gdf = gdf.drop_duplicates("Provider URN")
    return standardize_layer(
        gdf,
        "early_years",
        gdf["Provider URN"],
        gdf["Provider name"],
        gdf["Provider subtype"],
        gdf["Provider URN"],
    )


def load_naptan_transport(buffer: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if not NAPTAN_PATH.exists():
        raise FileNotFoundError(NAPTAN_PATH)
    stops = pd.read_csv(NAPTAN_PATH, low_memory=False)
    valid_types = {"BCT", "BCQ", "BCS", "RLY", "RPL", "RSE", "PLT", "MET", "TMU"}
    stops = stops.loc[
        stops["Status"].str.lower().eq("active") & stops["StopType"].isin(valid_types)
    ].copy()
    stops["Easting"] = pd.to_numeric(stops["Easting"], errors="coerce")
    stops["Northing"] = pd.to_numeric(stops["Northing"], errors="coerce")
    stops = stops.dropna(subset=["Easting", "Northing", "ATCOCode"])
    gdf = gpd.GeoDataFrame(
        stops,
        geometry=gpd.points_from_xy(stops["Easting"], stops["Northing"]),
        crs=BNG,
    )
    gdf = gdf.loc[gdf.geometry.within(buffer.geometry.iloc[0])].copy()
    gdf = gdf.drop_duplicates("ATCOCode")
    return standardize_layer(
        gdf,
        "public_transport",
        gdf["ATCOCode"],
        gdf["CommonName"],
        gdf["StopType"],
        gdf["ATCOCode"],
    )


def build_inventory(layers: dict[str, gpd.GeoDataFrame]) -> pd.DataFrame:
    rows = []
    for layer_name, gdf in layers.items():
        source, source_date, definition = LAYER_SOURCE[layer_name]
        rows.append(
            {
                "facility_layer": layer_name,
                "domain": MAIN_LAYER_DOMAIN.get(layer_name, SUPPLEMENT_LAYER_DOMAIN.get(layer_name)),
                "analysis_scope": MAIN_SCOPE if layer_name in MAIN_LAYER_DOMAIN else SUPPLEMENT_SCOPE,
                "source_dataset": source,
                "source_date": source_date,
                "operational_definition": definition,
                "destination_points_buffer_3km": len(gdf),
                "unique_source_records": gdf["source_record"].nunique(),
                "unique_facility_ids": gdf["facility_id"].nunique(),
            }
        )
    return pd.DataFrame(rows).sort_values(["analysis_scope", "domain", "facility_layer"])


def write_report(inventory: pd.DataFrame, osm_tag_counts: dict[str, Counter]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Nine-domain facility-layer inventory",
        "",
        "Generated by `london/scripts/21_prepare_multidomain_services.py`.",
        "",
        "The main analysis uses 13 facility layers nested in nine service domains. This inventory is restricted to the resident-wide framework; population-specific senior-care and employment supplements are outside its scope.",
        "",
        "| Scope | Domain | Facility layer | Source and date | Operational definition | Destination points (London + 3 km) |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for row in inventory.itertuples(index=False):
        lines.append(
            f"| {row.analysis_scope} | {row.domain} | {row.facility_layer} | "
            f"{row.source_dataset}, {row.source_date} | {row.operational_definition} | "
            f"{row.destination_points_buffer_3km:,} |"
        )
    lines.extend(
        [
            "",
            "## Boundary and source rules",
            "",
            "- All destination layers are clipped to the existing Greater London 3 km buffer before network routing.",
            "- Primary schools use open GIAS establishments whose phase is `Primary`; this excludes secondary, special and higher-education sites without relying on school-name text.",
            "- Early-years destinations exclude childminders, home childcarers and out-of-school-only provision because their addresses are private/redacted or they do not represent general under-five provision.",
            "- Public transport uses active NaPTAN access nodes for ATCO areas 490, 910 and 940 and excludes ferry-only points.",
            "- Public parks retain pedestrian entrances as routing destinations. Multiple entrances may refer to one park site.",
            "- OSM point and way features are deduplicated by layer, object type and object ID. Private or explicitly inactive features are excluded.",
            "",
            "## Interpretation limits",
            "",
            "- OSM-derived dining, sports, culture/community and daily-service layers measure mapped presence, not opening hours, capacity, affordability or service quality.",
            "- Polygonal OSM facilities are represented by an interior point and connected to the nearest retained walking-network node; unlike the park layer, their formal entrances are not separately modelled.",
            "- GIAS and Ofsted data represent registered establishments/providers, while NaPTAN represents access nodes rather than service frequency.",
        ]
    )
    if osm_tag_counts:
        lines.extend(["", "## OSM primary-tag counts", ""])
        for layer_name in sorted(osm_tag_counts):
            counts = ", ".join(
                f"`{tag}` {count:,}" for tag, count in osm_tag_counts[layer_name].most_common()
            )
            lines.append(f"- **{layer_name}:** {counts}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    buffer = load_buffer()
    codepoint = load_codepoint(buffer)
    layers = load_core_layers()
    layers.update(build_osm_layers(buffer))
    layers["primary_school"] = load_gias_primary_schools(buffer)
    layers["early_years"] = load_ofsted_early_years(codepoint, buffer)
    layers["public_transport"] = load_naptan_transport(buffer)

    missing = set(MAIN_LAYER_DOMAIN) - set(layers)
    if missing:
        raise RuntimeError(f"Missing facility layers: {sorted(missing)}")
    unexpected = set(layers) - set(MAIN_LAYER_DOMAIN)
    if unexpected:
        raise RuntimeError(f"Unexpected non-core facility layers: {sorted(unexpected)}")
    if len(MAIN_LAYER_DOMAIN) != 13:
        raise AssertionError("The main multidomain design must contain exactly 13 facility layers")

    osm_tag_counts: dict[str, Counter] = {}
    for layer_name, gdf in sorted(layers.items()):
        write_gpkg(gdf, layer_name)
        if layer_name in OSM_LAYERS:
            osm_tag_counts[layer_name] = Counter(gdf["primary_tag"].fillna(""))
        log(f"wrote {layer_name}: {len(gdf):,} destination points")

    inventory = build_inventory(layers)
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY_PATH, index=False, quoting=csv.QUOTE_MINIMAL)
    write_report(inventory, osm_tag_counts)
    log(f"wrote {INVENTORY_PATH}")
    log(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
