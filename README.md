# Beyond the 15-Minute Threshold

Reproducibility materials for **Wanqi Liu's CASA0010 Dissertation**, MSc Smart Cities and Urban Analytics, UCL Centre for Advanced Spatial Analysis (August 2026).

## Study

This dissertation examines pedestrian access to everyday services across Greater London. Thirteen facility layers are organised into nine equally weighted service domains and routed from 6,672 clipped 500 m grid cells representing 9.09 million residents. The analysis measures:

- **service completeness**: domains reachable within a 15-minute walk;
- **walking burden**: equal-domain mean walking time;
- **nearby choice**: distinct facilities and domains with at least two facilities within 15 minutes; and
- associations between these outcomes and population density, building coverage, street grain and local walking-network reach.

Headline results reproduced by the released tables are:

- all nine domains are reachable within 15 minutes from **54.8% of grid cells** and by **80.3% of residents**;
- **62.2% of residents** can reach at least two facilities in every domain; and
- pooled out-of-fold R-squared is **0.785** for domains reached, **0.803** for mean walking time and **0.738** for facility count.

## Repository contents

```text
london/
  scripts/                  analysis and figure-generation scripts
  docs/                     data dictionary, inventory and QA notes
  outputs/tables/           released derived results used in the thesis
  outputs/metadata/         run metadata and provenance
tests/                      lightweight checks against reported results
thesis/                     LaTeX source, fonts and referenced figures
DATA_SOURCES.md             raw-data sources and expected local inputs
requirements.txt            pinned Python analysis environment
Dissertation_Wanqi_Liu.pdf  unsigned public copy of the dissertation
```

Raw geospatial inputs are not redistributed because they are large and have source-specific licences. The released derived CSV files are sufficient to verify the main descriptive and model results. `DATA_SOURCES.md` identifies the official sources needed to rebuild the pipeline.

## Quick verification

With Python 3.12 or a compatible recent version:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests verify the analysis population, headline accessibility percentages and the three reported out-of-fold model statistics.

## Full analysis order

Run scripts from the repository root. They resolve paths relative to this repository and create missing output directories.

```text
01_prepare_london_services.py
01b_prepare_london_buffer_services.py
02_prepare_spatial_framework.py
06_build_urban_morphology_indicators.py
06b_add_income_deprivation_context.py
21_prepare_multidomain_services.py
22_validate_multidomain_services.py
23_build_nine_domain_accessibility.py
29_build_nine_domain_opportunity_depth.py
31_model_nine_domain_morphology.py
34_model_domain_residual_configurations.py
```

Scripts numbered 24 onward produce the thesis figures from the processed data and released tables. The historical filename `opportunity_depth` is retained in a small number of machine-readable artifacts; the dissertation reports the same measure as **nearby choice** or **facility count**.

## Thesis build

From `thesis/`, compile with Tectonic:

```bash
tectonic main.tex --outdir build
```

The public source and PDF omit the handwritten declaration signature. The signed submission copy is not included in this repository.

## Licence and attribution

Code in this repository is released under the MIT License. Data remain subject to their original providers' terms. In particular, OpenStreetMap data are © OpenStreetMap contributors and licensed under ODbL; Ordnance Survey open data contain OS data © Crown copyright and database right; Office for National Statistics geography and statistics are used under the Open Government Licence.

## Citation

Please cite the dissertation using the metadata in `CITATION.cff`.
