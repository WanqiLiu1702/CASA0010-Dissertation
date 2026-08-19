from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "london" / ".python_packages"
sys.path.insert(0, str(PKG))

import geopandas as gpd
import pandas as pd


LONDON = ROOT / "london"
SERVICES_DIR = LONDON / "processed_data" / "multidomain" / "services_buffer_3km"
BUFFER_PATH = LONDON / "processed_data" / "boundaries" / "greater_london_buffer_3km.gpkg"
INVENTORY_PATH = LONDON / "outputs" / "tables" / "multidomain" / "facility_layer_inventory.csv"
QA_PATH = LONDON / "outputs" / "tables" / "multidomain" / "facility_layer_qa.csv"
REPORT_PATH = LONDON / "docs" / "multidomain_service_qa.md"
EXPECTED_CRS = "EPSG:27700"


def load_prepare_module():
    path = Path(__file__).with_name("21_prepare_multidomain_services.py")
    spec = importlib.util.spec_from_file_location("prepare_multidomain_services", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_layer(
    layer_name: str,
    expected_domain: str,
    buffer_geometry,
) -> tuple[dict[str, object], list[str]]:
    path = SERVICES_DIR / f"{layer_name}.gpkg"
    failures: list[str] = []
    if not path.exists():
        return {"facility_layer": layer_name, "file_exists": False}, [f"missing file: {path}"]

    gdf = gpd.read_file(path, layer=layer_name)
    required_columns = {
        "facility_id",
        "facility_layer",
        "domain",
        "analysis_scope",
        "name",
        "primary_tag",
        "source_dataset",
        "source_date",
        "source_record",
        "source_file",
        "geometry",
    }
    missing_columns = required_columns - set(gdf.columns)
    if missing_columns:
        failures.append(f"{layer_name}: missing columns {sorted(missing_columns)}")

    count = len(gdf)
    crs_ok = gdf.crs is not None and gdf.crs.to_string().upper() == EXPECTED_CRS
    nonempty_geometry = int(gdf.geometry.notna().sum() - gdf.geometry.is_empty.sum())
    valid_geometry = int(gdf.geometry.is_valid.sum())
    point_geometry = int(gdf.geom_type.eq("Point").sum())
    within_buffer = int(gdf.geometry.within(buffer_geometry).sum())
    unique_ids = int(gdf["facility_id"].nunique(dropna=True)) if "facility_id" in gdf else 0
    blank_ids = (
        int(gdf["facility_id"].fillna("").astype(str).str.strip().eq("").sum())
        if "facility_id" in gdf
        else count
    )
    duplicate_coordinates = int(gdf.geometry.to_wkb().duplicated().sum())
    blank_names = int(gdf["name"].fillna("").str.strip().eq("").sum()) if "name" in gdf else count
    source_records = int(gdf["source_record"].nunique(dropna=True)) if "source_record" in gdf else 0
    domain_ok = "domain" in gdf and set(gdf["domain"].dropna().unique()) == {expected_domain}
    layer_name_ok = (
        "facility_layer" in gdf
        and set(gdf["facility_layer"].dropna().unique()) == {layer_name}
    )
    scope_ok = (
        "analysis_scope" in gdf
        and set(gdf["analysis_scope"].dropna().unique()) == {"main_9_domain"}
    )

    checks = {
        "nonempty layer": count > 0,
        "EPSG:27700 CRS": crs_ok,
        "nonempty geometry": nonempty_geometry == count,
        "valid geometry": valid_geometry == count,
        "point geometry": point_geometry == count,
        "inside 3 km buffer": within_buffer == count,
        "unique facility_id": unique_ids == count,
        "nonblank facility_id": blank_ids == 0,
        "expected domain": domain_ok,
        "expected layer name": layer_name_ok,
        "main framework scope": scope_ok,
    }
    failures.extend(f"{layer_name}: failed {label}" for label, passed in checks.items() if not passed)

    row = {
        "facility_layer": layer_name,
        "domain": expected_domain,
        "file_exists": True,
        "destination_points": count,
        "unique_facility_ids": unique_ids,
        "unique_source_records": source_records,
        "duplicate_coordinate_points": duplicate_coordinates,
        "blank_names": blank_names,
        "blank_name_pct": round(100 * blank_names / count, 2) if count else 0.0,
        "crs_ok": crs_ok,
        "all_geometry_nonempty": nonempty_geometry == count,
        "all_geometry_valid": valid_geometry == count,
        "all_geometry_point": point_geometry == count,
        "all_within_buffer_3km": within_buffer == count,
        "facility_ids_unique": unique_ids == count,
        "facility_ids_nonblank": blank_ids == 0,
        "domain_mapping_ok": domain_ok,
        "layer_name_ok": layer_name_ok,
        "analysis_scope_ok": scope_ok,
        "qa_pass": all(checks.values()),
    }
    return row, failures


def write_report(qa: pd.DataFrame, inventory: pd.DataFrame) -> None:
    domain_summary = (
        qa.groupby("domain", as_index=False)
        .agg(facility_layers=("facility_layer", "count"), destination_points=("destination_points", "sum"))
        .sort_values("domain")
    )
    total_points = int(qa["destination_points"].sum())
    lines = [
        "# Nine-domain service-data QA",
        "",
        "Generated by `london/scripts/22_validate_multidomain_services.py`.",
        "",
        f"All {len(qa)} core facility layers passed structural and spatial QA. The standardised data contain {total_points:,} routing destination points across nine service domains.",
        "",
        "## Domain totals",
        "",
        "| Domain | Facility layers | Routing destination points |",
        "| --- | ---: | ---: |",
    ]
    for row in domain_summary.itertuples(index=False):
        lines.append(f"| {row.domain} | {row.facility_layers:,} | {row.destination_points:,} |")

    lines.extend(
        [
            "",
            "## Layer checks",
            "",
            "| Facility layer | Points | Unique source records | Co-located duplicate points | Blank names | QA |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in qa.sort_values(["domain", "facility_layer"]).itertuples(index=False):
        lines.append(
            f"| {row.facility_layer} | {row.destination_points:,} | "
            f"{row.unique_source_records:,} | {row.duplicate_coordinate_points:,} | "
            f"{row.blank_names:,} | {'PASS' if row.qa_pass else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## QA rules and interpretation",
            "",
            "- Every layer must be non-empty, use EPSG:27700 point geometry, contain unique nonblank `facility_id` values, match its assigned domain, and fall strictly inside the existing Greater London 3 km buffer.",
            "- Co-located points are reported but are not treated as failures. They can represent multiple registered providers at one postcode, several services at one address, or multiple source records sharing an access location.",
            "- `destination_points` is the routing count, not always a count of distinct real-world sites. Public parks are represented by pedestrian entrances and NaPTAN contains stop/station access nodes.",
            "- Blank names are permitted because routing requires a stable ID and geometry, not a display name. The source-specific identifier remains mandatory.",
        ]
    )

    inventory_total = int(inventory["destination_points_buffer_3km"].sum())
    if inventory_total != total_points:
        raise AssertionError(
            f"Inventory total {inventory_total:,} does not match QA total {total_points:,}"
        )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    prepare = load_prepare_module()
    expected_layers = prepare.MAIN_LAYER_DOMAIN
    if len(expected_layers) != 13 or len(set(expected_layers.values())) != 9:
        raise AssertionError("Expected exactly 13 facility layers in nine domains")

    buffer = gpd.read_file(BUFFER_PATH, layer="greater_london_buffer_3km").to_crs(EXPECTED_CRS)
    buffer_geometry = buffer.geometry.iloc[0]
    rows: list[dict[str, object]] = []
    failures: list[str] = []
    for layer_name, domain in expected_layers.items():
        row, layer_failures = validate_layer(layer_name, domain, buffer_geometry)
        rows.append(row)
        failures.extend(layer_failures)

    qa = pd.DataFrame(rows).sort_values(["domain", "facility_layer"])
    QA_PATH.parent.mkdir(parents=True, exist_ok=True)
    qa.to_csv(QA_PATH, index=False)
    if failures:
        raise AssertionError("\n".join(failures))

    inventory = pd.read_csv(INVENTORY_PATH)
    if set(inventory["facility_layer"]) != set(expected_layers):
        raise AssertionError("Inventory facility-layer set does not match the 13-layer design")
    write_report(qa, inventory)
    print(f"[22] PASS: 13 layers, 9 domains, {int(qa['destination_points'].sum()):,} points")
    print(f"[22] wrote {QA_PATH}")
    print(f"[22] wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
