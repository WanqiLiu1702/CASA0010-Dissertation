# Data sources

The pipeline expects source data beneath `london/raw_data/`. Raw files are not included in the repository. The table below records the providers and official download pages used to assemble the analysis.

| Input | Provider and official source | Purpose |
|---|---|---|
| Greater London and borough boundaries | [Greater London Authority, London Datastore](https://data.london.gov.uk/) | Study boundary, borough summaries and map context |
| LSOA boundaries and 2024 population estimates | [Office for National Statistics Open Geography Portal](https://geoportal.statistics.gov.uk/) and [ONS population estimates](https://www.ons.gov.uk/peoplepopulationandcommunity/populationandmigration/populationestimates) | Population allocation to the 500 m analysis grid |
| OpenStreetMap extracts for Greater London and adjacent counties | [Geofabrik England downloads](https://download.geofabrik.de/europe/united-kingdom/england.html) | Pedestrian network and OSM-derived service destinations |
| GP practices and community pharmacies | [NHS England Organisation Data Service downloads](https://digital.nhs.uk/services/organisation-data-service/data-downloads) | Basic healthcare facilities |
| Primary schools | [Get Information about Schools downloads](https://get-information-schools.service.gov.uk/Downloads) | Education and learning facilities |
| Registered early-years providers | [Ofsted childcare providers and inspections data](https://www.gov.uk/government/statistical-data-sets/childcare-providers-and-inspections-management-information) | Education and learning facilities |
| Public parks and open space | [OS Open Greenspace](https://osdatahub.os.uk/downloads/open) | Green public space |
| Postcode coordinates | [OS Code-Point Open](https://osdatahub.os.uk/downloads/open) | Geocoding records supplied by postcode |
| Public-transport access points | [National Public Transport Access Nodes (NaPTAN)](https://data.gov.uk/dataset/ff93ffc1-6656-47d8-9155-85ea0b8f2251/national-public-transport-access-nodes-naptan) | Public transport facilities |
| Town-centre boundaries | [Greater London Authority town-centre boundaries](https://data.london.gov.uk/dataset/town-centre-boundaries) | Contextual distance measure |
| Income deprivation | [English indices of deprivation 2025](https://www.gov.uk/government/statistics/english-indices-of-deprivation-2025) | Contextual deprivation measure |

## Expected local layout

The source filenames used during the study are documented in the path constants at the top of scripts `01`, `01b`, `02`, `06`, `06b` and `21`. The main folders are:

```text
london/raw_data/
  boundaries/
  population/
  osm/
  NHS/
  GIAS/
  Ofsted/
  OS_Open_Greenspace/
  Code_Point_Open/
  NaPTAN/
  town_centres/
  deprivation/
```

Provider releases may rename downloaded archives. If a current release has a different filename, update only the corresponding path constant; retain the fields listed in `london/docs/multidomain_data_dictionary.md`.

## Coordinate and routing assumptions

- Spatial processing uses British National Grid (EPSG:27700).
- Walking time is based on pedestrian-network distance at 80 metres per minute.
- Service accessibility is evaluated from the nearest network node assigned to each clipped 500 m grid cell.
- The primary threshold is 15 minutes; threshold curves are also released for verification.
