# Core nine-domain facility data dictionary

This document defines the resident-wide facility data used by the nine-domain analysis. The core dataset contains exactly 13 routing layers nested in nine service domains. Senior care and employment are not part of this data package.

## Domain and layer specification

| Domain | Standardized layer | Included facilities | Primary source | Main exclusion or qualification |
| --- | --- | --- | --- | --- |
| 1. Shopping and supply | `food_retail` | Supermarkets, convenience stores, grocery shops and greengrocers | OpenStreetMap, 2026-05-31 | Existing food-retail extraction; private/inactive records excluded by the source pipeline |
| 2. Food and dining | `dining_social` | Restaurants, cafes and bakeries | OpenStreetMap, 2026-05-31 | `amenity=restaurant/cafe` or `shop=bakery`; explicitly private or inactive objects excluded |
| 3. Basic healthcare | `gp_primary_care` | Active GP/primary-care organisations | NHS Organisation Data Service, 2026-05-31 | Active organisations with prescribing role `RO76` |
| 3. Basic healthcare | `pharmacy` | Active community-pharmacy organisations | NHS Organisation Data Service, 2026-05-31 | Active organisations with subtype `RO182` |
| 4. Education and learning | `primary_school` | Open primary-phase establishments | Department for Education GIAS, 2026-08-08 | Status must be `Open`; phase must be `Primary` |
| 4. Education and learning | `early_years` | Registered early-years provision on non-domestic premises | Ofsted, 2026-06-30 | Active, Early Years Register, non-domestic; childminders, home childcarers and out-of-school-only care excluded |
| 5. Green public space | `public_park` | Pedestrian entrances to public parks and gardens | OS Open Greenspace, 2026-05-31 | Destination count is entrance points rather than unique park sites |
| 6. Sports and recreation | `leisure_centre` | Sports centres, fitness centres and swimming facilities | OpenStreetMap, 2026-05-31 | `leisure=sports_centre/fitness_centre/swimming_pool` or `amenity=leisure_centre`; explicitly private/inactive objects excluded |
| 6. Sports and recreation | `play_sports_ground` | Pitches, playgrounds and tracks | OpenStreetMap, 2026-05-31 | Mapped facilities not explicitly marked private/inactive; public access is not guaranteed when OSM access tags are missing |
| 7. Culture and community | `library` | Libraries | OpenStreetMap, 2026-05-31 | `amenity=library`; explicitly private/inactive objects excluded |
| 7. Culture and community | `community_culture` | Community/social/arts centres, theatres, cinemas, event venues, galleries and museums | OpenStreetMap, 2026-05-31 | Qualifying `amenity` or `tourism` tags; explicitly private/inactive objects excluded |
| 8. Daily life and public services | `daily_public_services` | Post offices, banks/ATMs, toilets, laundry/dry cleaning, tailoring, shoe/key/copy and household-repair services | OpenStreetMap, 2026-05-31 | Qualifying `amenity` or `shop` tags; explicitly private/inactive objects excluded |
| 9. Public transport | `public_transport` | Active bus, rail, Underground/metro and tram access nodes | Department for Transport NaPTAN, acquired 2026-08-09 | Active BCT/BCQ/BCS/RLY/RPL/RSE/PLT/MET/TMU records; ferry-only nodes excluded |

## Standard output structure

Each layer is stored as a point GeoPackage in:

`london/processed_data/multidomain/services_buffer_3km/<facility_layer>.gpkg`

Every GeoPackage uses EPSG:27700 and contains the following fields.

| Field | Meaning |
| --- | --- |
| `facility_id` | Unique routing-destination identifier within the layer |
| `facility_layer` | One of the 13 standardized layer names above |
| `domain` | One of the nine functional-domain identifiers |
| `analysis_scope` | Fixed to `main_9_domain` for this data package |
| `name` | Source display name where available; may be blank |
| `primary_tag` | Source type or the exact OSM tag value that caused inclusion |
| `source_dataset` | Dataset publisher/source name |
| `source_date` | Version, snapshot or acquisition date used by the analysis |
| `source_record` | Stable identifier of the underlying source record or parent site |
| `source_file` | Originating input file where record-level file provenance is relevant |
| `geometry` | Point used as the network-routing destination |

## Spatial and counting rules

- All destinations are retained only when their routing point falls inside the existing Greater London 3 km buffer. This limits edge effects without changing the Greater London analysis grid.
- Point and way features extracted from OSM are deduplicated by facility layer, OSM object type and OSM ID. A polygonal way is represented by an interior point.
- Public parks retain multiple pedestrian entrances because residents can reach the same site through different access points. `source_record` links those entrances to the park site.
- NaPTAN is an access-node dataset. Its point count must not be described as the number of unique stations or routes.
- Ofsted providers are geocoded to Code-Point postcode coordinates. Multiple providers can therefore share one coordinate while retaining separate provider URNs.
- Co-located source records are retained. Network routing is unaffected by duplicate coordinates because destination nodes are seeded once at their minimum connector distance.

## Reproduction and QA

Run the following scripts in order:

1. `london/scripts/21_prepare_multidomain_services.py` rebuilds the 13 standardized layers and the source inventory.
2. `london/scripts/22_validate_multidomain_services.py` verifies layer presence, schema, CRS, geometry type and validity, buffer containment, ID uniqueness, domain assignment and agreement with the inventory.

Generated audit artifacts are:

- `london/outputs/tables/multidomain/facility_layer_inventory.csv`
- `london/outputs/tables/multidomain/facility_layer_qa.csv`
- `london/docs/multidomain_service_inventory.md`
- `london/docs/multidomain_service_qa.md`

## Known data limitations

- OSM completeness and tagging consistency vary geographically. These layers measure mapped facility presence, not capacity, quality, affordability or opening hours.
- GIAS and Ofsted represent registered establishments/providers, not available places or admissions eligibility.
- NaPTAN presence does not measure service frequency, reliability, fares or interchange quality.
- Postcode geocoding can place several providers at the same generalized delivery point.
- The subsequent accessibility experiment must aggregate constituent layers within their domain before applying equal weights across domains; the 13 layers must not be combined through one global maximum-nearest-time statistic.
