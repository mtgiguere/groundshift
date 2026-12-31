# Groundshift — Architecture

This document describes the technical design of Groundshift: how the system is structured, why key decisions were made, and how the pieces fit together. It is written for contributors and technical partners who want to understand or extend the system at depth.

For the project mission and getting started, see [README.md](../README.md).
For plugin development, see [PLUGIN.md](PLUGIN.md).

---

## Design Principles

**Climate first; observation as a check.** Suitability is scored from climate: the crop's requirements, FAO's methods where FAO has them, and the climate data named on every output. Satellite imagery is optional (`--imagery`). Where observed vegetation (Sentinel-2 NDVI; Landsat's NDVI trend) disagrees with the climate score, the disagreement is reported as a signal, not corrected away.

**Say what might not be true.** Every result names the data and models that produced it, and carries caveats: uncited thresholds, limits the profile cannot score, inputs held at their normals, and each method's known weaknesses. Calibration anchors, places where a crop is known to grow well or known to be under stress, are scored on every describe run, and an anchor that scores below its floor raises an alert. Opportunity and loss zones carry a confidence tier: low from the projections alone, medium where the Landsat vegetation trend in the zone's own cells agrees. A per-cell confidence surface exists in the result model, but it is not reported yet. With no plugins it is 1 everywhere.

**Plugins can only lower a score.** The climate envelope owns suitability. A plugin submits modifiers: a factor between 0 and 1, with a probability and a confidence. The aggregator applies them by threat tier, and no plugin can raise a score above the envelope's (see Suitability Model). No plugin ships today; PLUGIN.md documents the contract.

**Crop profiles are configuration, not code.** Adding a crop means writing a YAML file, and the pipeline stays generic. Every threshold in a profile cites its source, or says why it cannot (`uncited`); the loader refuses one that does neither.

**The pipeline has no knowledge of clients.** The pipeline writes files: the console report, GIS files (`--out`), and zone JSON (`scripts/export_emerging.py`). Clients read those files, whether that is the QGIS plugin, any GIS, or the REST API, and no pipeline code knows which one will. A run database and cloud storage are planned, not built.

**TDD throughout.** Every component is tested before it is implemented, and no untested code merges. This applies equally to human-written and AI-assisted code. Unit tests are not enough on their own: real-data integration tests run each phase end to end, and expected values come from outside sources (FAO-56's worked examples, GAEZ's tables) where possible.

---

## System Overview

### Pipeline

```
Data, downloaded once by scripts/ingest/ (gitignored; licences in each script)
  WorldClim 2.1   1970–2000 normals; historical monthly weather (any period 1960–2021);
                  CMIP6 downscaled projections; elevation; solar radiation, wind and
                  vapour pressure (held at their normals)
  ERA5            annual means only (--source era5)
  GAEZ v4 tables  agro-climatic constraints (wheat, maize, cacao, coffee)
  GAEZ v5 layers  comparison only (--gaez)
  Monfreda 2008   harvested area: where anchors are judged
  Sentinel-2, Landsat   observed NDVI (--imagery)
  Prindex         land-tenure insecurity: Prescribe context, never scored
        │
        ▼
Crop profile (crop_profiles/*.yaml)  +  run settings (climate_variables.yaml: ET0, dry months)
        │
        ▼
Core engine (groundshift/core)
  envelope     thresholds and GAEZ v4 seasons → a 0–1 score per cell: the gate
  plugins      modifiers that can only lower the score (none ship today)
  calibration  anchors scored against their floors; alerts
  reference    agreement with GAEZ v5
  imagery      divergence from observed NDVI; NDVI trend
  phases       describe (now) → predict (CMIP6) → prescribe (change, zones, alternatives)
        │
        ▼
Outputs: console report · GIS files (--out) · zone JSON (scripts/export_emerging.py)
```

### Delivery

```
groundshift run ... [--out folder]
   ├── console report: provenance, caveats, anchors, GAEZ v5 agreement
   ├── --out: GeoTIFF + GeoPackage + run.json + report.txt ──▶ QGIS plugin, ArcGIS Pro, any GIS
   └── scripts/export_emerging.py ──▶ data/results/emerging/*.json ──▶ REST API (FastAPI)

Planned: a run database (PostGIS), cloud storage, web and mobile apps, offline packages
(MBTiles, KMZ) built after each run.
```

Clients read files the pipeline wrote, and none reaches into the engine. The QGIS plugin runs the engine as its own program and loads its `--out` files. The REST API serves the zone JSON and any MBTiles files on disk. Offline packages are planned: `scripts/export_mbtiles.py` and `scripts/export_kmz.py` are library functions that nothing calls yet, and they read `lat`/`lon` coordinates where the engine's grids have `y`/`x`.

---

## Repository Structure

```
groundshift/
├── groundshift/                         # The engine
│   ├── __main__.py                      # python -m groundshift
│   ├── cli.py                           # groundshift run (describe | predict | prescribe) and groundshift list
│   ├── core/
│   │   ├── envelope/                    # The climate envelope: every score starts here
│   │   │   ├── threshold.py             # ClimateThreshold: trapezoid scoring of one variable
│   │   │   ├── scorer.py                # EnvelopeScorer: Liebig's minimum over thresholds
│   │   │   ├── profile_loader.py        # envelope_scorer_from_profile(dict) → EnvelopeScorer
│   │   │   ├── yaml_loader.py           # load_profile_from_yaml: reads a profile and refuses what can't be true
│   │   │   ├── climate_envelope.py      # compute_envelope: thresholds and seasons → 0–1 score; scored_variables, uses_et0
│   │   │   ├── water.py                 # for_water_regime: rain-fed, irrigated, --rainfall, --inputs applied to a profile
│   │   │   ├── caveats.py               # profile_caveats: what might not be true, printed with every result
│   │   │   ├── ecocrop.py               # FAO Ecocrop growing season (planting window; no shipped profile uses it)
│   │   │   ├── gaez_profile.py          # GAEZ v4 annual crop types: temperature profile and heat units (fc1)
│   │   │   ├── winter.py                # GAEZ v4 winter crops: dormancy, cold kill (snow-adjusted), vernalization
│   │   │   ├── perennial.py             # GAEZ v4 perennials (cacao, coffee): the year's temperature profile, humidity, Table 4-1
│   │   │   ├── crop_water.py            # GAEZ v4 crop water balance (fc2) and reference balance (growing period)
│   │   │   ├── agro_climatic.py         # GAEZ v4 agro-climatic constraints (fc3), Appendix 5-1
│   │   │   ├── daily.py                 # monthly climate → GAEZ's pseudo-daily weather (seasonal curve, even rain)
│   │   │   ├── et0.py                   # ET0, one method a run: FAO-56 Penman-Monteith (default) or Hargreaves
│   │   │   ├── water_balance.py         # dry_months: months with rainfall below a fraction of ET0
│   │   │   ├── humidity.py              # relative humidity from WorldClim vapour pressure (FAO-56 Eqs. 11, 12, 19), held
│   │   │   ├── calculators.py           # load_calculators, load_et0: climate_variables.yaml's definitions
│   │   │   ├── monthly.py               # MonthlyClimate, MonthlyClimateProvider, the bioclim calculators
│   │   │   ├── monthly_source.py        # MonthlyClimateSource: a monthly provider + calculators + ET0 = a ClimateDataSource
│   │   │   ├── climate_source.py        # ClimateDataSource ABC: fetch(variable, region, time_range), provenance
│   │   │   ├── worldclim_monthly_provider.py  # WorldClim 1970–2000 normals; any period 1960–2021 from historical weather
│   │   │   ├── worldclim_future_source.py     # WorldClim CMIP6 projections: each model on its own, then averaged
│   │   │   ├── worldclim_source.py      # WorldClim bioclim layers and WorldClimElevationSource
│   │   │   ├── manifest_provider.py     # an organisation's own monthly GeoTIFFs, averaged onto WorldClim's grid
│   │   │   └── era5_source.py           # ERA5: annual temperature, rainfall and altitude only
│   │   ├── phases/
│   │   │   ├── describe.py              # DescribePhaseRunner: suitability now, optional imagery and GAEZ v5
│   │   │   ├── predict.py               # PredictPhaseRunner: suitability per scenario and period
│   │   │   └── prescribe.py             # PrescribePhaseRunner: change surfaces (projected − current)
│   │   ├── calibration/
│   │   │   ├── anchor_loader.py         # load_anchors_from_profile → CalibrationAnchor list
│   │   │   ├── anchor_scorer.py         # score_anchors: each anchor against its floor; alerts
│   │   │   └── crop_area.py             # Monfreda harvested area on the score grid: anchors judged where the crop grows
│   │   ├── reference/
│   │   │   ├── gaez_source.py           # GaezSource: a GAEZ v5 layer (suitability index or climate-only fc0)
│   │   │   └── gaez_comparison.py       # compare_with_gaez: r, mean difference, mean absolute difference
│   │   ├── imagery/
│   │   │   ├── imagery_source.py        # ImagerySource ABC
│   │   │   ├── sentinel2_source.py      # Sentinel-2 NDVI composite (GeoTIFF)
│   │   │   ├── landsat_source.py        # Landsat NDVI trend, NDVI/year, and each year's NDVI by sensor correction (GeoTIFF)
│   │   │   ├── landsat_sensors.py       # TM, ETM+ and OLI put on one scale: region fit, Roy et al. 2016, or none
│   │   │   ├── trend.py                 # ols_slope: each cell's least-squares slope over the years it was seen
│   │   │   ├── mann_kendall.py          # Mann-Kendall with Hamed and Rao's autocorrelation correction; Sen's slope
│   │   │   ├── scene_reader.py          # scenes onto 0.1° cells at overviews, clouds masked per pixel (downloads)
│   │   │   └── divergence.py            # climate suitability minus observed NDVI rescaled to 0–1
│   │   ├── opportunity/
│   │   │   ├── gain_zone_detector.py    # opportunity zones: below 0.3 now, rising by more than 0.1
│   │   │   ├── loss_zone_detector.py    # loss zones: 0.3 or more now, falling by more than 0.1
│   │   │   ├── zone_confidence.py       # a zone's tier: low, or medium where its cells' Landsat trend agrees
│   │   │   ├── trend_rules.py           # ZoneJudge: what "agrees" means (sign, size, significance or both)
│   │   │   ├── alternatives.py          # other crops ranked by projected suitability in the loss zones (Prescribe)
│   │   │   └── transition_recommender.py  # other crops by overlap of their `thresholds` (the API's /transitions)
│   │   ├── context/
│   │   │   └── land_tenure.py           # Prindex national tenure insecurity: Prescribe context, never scored
│   │   ├── observations/
│   │   │   ├── field_observations.py    # load_observations: field_observations/ read and checked (Field Observations)
│   │   │   └── rule_check.py            # check_record: a vegetation record judged by each trend rule
│   │   ├── aggregator.py                # plugin modifiers by threat tier; the envelope is the ceiling
│   │   ├── scorer.py                    # runs a phase's plugins against the envelope; names each plugin's data
│   │   ├── grid.py                      # require_same_grid, on_grid: no silent mixing of grids
│   │   └── utils/raster.py              # geodataframe_to_modifier: rasterize polygons to a modifier
│   ├── plugins/
│   │   ├── base.py                      # GroundshiftPlugin ABC (the contract; see PLUGIN.md)
│   │   ├── registry.py                  # PluginRegistry: register, get, list; duplicate ids refused
│   │   ├── auto_registry.py             # build_plugin_registry: empty today, no plugin ships
│   │   └── layer_io.py                  # read_layer: a plugin's NetCDF layer, clipped, north first
│   ├── models/                          # Dataclasses passed between stages (results, zones, anchors, modifiers, BoundingBox, TimeRange)
│   ├── regions/resolver.py              # resolve_region, region_countries: the named regions
│   ├── outputs/gis.py                   # GisOutput: grids as GeoTIFF, anchors as GeoPackage, run.json, report.txt
│   └── api/                             # FastAPI: create_app(profiles_dir, results_dir, mbtiles_dir, plugin_data_dir)
│       └── routes/                      # crops, regions, emerging, runs, packages, transitions, plugins
│
├── crop_profiles/                       # One YAML per crop; the file name is the --crop id
│   ├── coffee.yaml                      # Coffea arabica: GAEZ v4's arabica, a perennial
│   ├── tea.yaml                         # Camellia sinensis: literature bands, bio 5 heat limit
│   ├── wine_grape.yaml                  # Vitis vinifera: Jones's growing-season temperature, Ecocrop rainfall
│   ├── olive.yaml                       # Olea europaea: Ecocrop rainfall (cited); temperature uncited
│   ├── wheat.yaml                       # Triticum aestivum: GAEZ v4's spring, winter, sub-tropical and tropical highland wheat
│   ├── maize.yaml                       # Zea mays: GAEZ v4's tropical lowland, tropical highland and temperate maize
│   └── cacao.yaml                       # Theobroma cacao: GAEZ v4's common and hybrid cocoa, a perennial
├── climate_variables.yaml               # Run settings: ET0 method and wind height; dry-month fraction
├── field_observations/                  # What people on the ground saw: <region>/<contributor>.yaml; TEMPLATE.yaml;
│                                        #   local/ (gitignored) for files that may not be shared
│
├── scripts/
│   ├── ingest/                          # Downloads: WorldClim (normals, historical, CMIP6), ERA5, GAEZ v5 layers,
│   │                                    #   GAEZ v4 tables, Monfreda, Prindex, Sentinel-2, Landsat
│   ├── fixtures/                        # Build the committed CI fixtures (CRU TS clips, ETOPO1 elevation)
│   ├── check_et0.py                     # Hargreaves against Penman-Monteith in a region (FAO-56 asks for it)
│   ├── check_imagery_mask.py            # the downloads' overview cloud mask against full-resolution masking
│   ├── check_landsat_sensors.py         # TM, ETM+ and OLI NDVI compared where they overlap (kept scenes)
│   ├── check_trend_rules.py             # the zone trend rules' chance rates, robustness, and field records; the test simulated
│   ├── check_field_observations.py      # checks the field observation files and says what they hold
│   ├── check_audit.py                   # pip-audit with ignores that expire (CI)
│   ├── mutation_audit.py                # random operator-flip mutation sampling of key files
│   ├── export_emerging.py               # prescribe → zone JSON for the API
│   ├── export_mbtiles.py, export_kmz.py # zone mask → MBTiles / KMZ (library functions; not wired in)
│   └── build_qgis_plugin.py             # zips qgis_plugin/groundshift_qgis for QGIS's Install from ZIP
│
├── qgis_plugin/groundshift_qgis/        # QGIS plugin: runs the engine as its own program, loads run.json's layers styled
│
├── tests/
│   ├── unit/                            # One folder per package; runs in CI
│   │   ├── crops/                       # each shipped profile loads and scores as cited
│   │   ├── science/                     # every crop on real CRU TS climate clips, offline (tests/fixtures/cruts)
│   │   └── qgis_plugin_core/            # the plugin's QGIS-free parts
│   ├── integration/                     # real data end to end (WorldClim, CMIP6, GAEZ, Monfreda, Prindex); skipped when absent
│   ├── in_qgis/                         # plugin tests with QGIS's own Python (skipped elsewhere)
│   └── fixtures/                        # CRU TS 4.10 clips (ODbL, with NOTICE) and ETOPO1 elevation, both real data
│
├── data/                                # Gitignored. Each ingest script says what goes where:
│   │                                    #   worldclim/10m (normals; <period>/ for historical), worldclim/future,
│   │                                    #   era5, gaez, monfreda, context, sentinel2, landsat, plugin_data,
│   │                                    #   results/emerging and mbtiles (read by the API)
├── docs/                                # ARCHITECTURE.md (this file), PLUGIN.md, USAGE.md
├── .github/workflows/ci.yml             # ruff, the unit and science tests, pip-audit
├── pyproject.toml
└── README.md
```

---

## Three-Phase Pipeline

Each run executes one phase. Phases share a region, a crop profile and a baseline, and Prescribe runs Describe and Predict itself.

### Phase 1: Describe

**Question:** What is happening now?

**Inputs:**
- The crop profile, in its water regime (`--water`, `--rainfall`, `--inputs`).
- The baseline climate:
  - WorldClim 2.1 averaged over 1981–2000 by default (`--baseline`: any period from 1960 to 2021, or 1970–2000 for the published normals);
  - or your own monthly GeoTIFFs (a manifest);
  - or ERA5 annual means (`--source era5`).
- Optional imagery: a Sentinel-2 NDVI composite over one calendar year (2023 by default); and the Landsat NDVI trend, an OLS slope over 1985 to the end year (2023 by default), each cell fitted on the years it was seen. Each region has its own file (`sentinel2_ndvi_{region}.tif`, `landsat_ndvi_trend_{region}.tif`) on the region's 0.1° cells, with clouds masked pixel by pixel and how it was made in its tags (**Imagery Downloads** below).
- Monfreda harvested area, where the anchors are judged.
- GAEZ v5 layers, for comparison (`--gaez`).
- Planned: SoilGrids soil properties, JRC Global Surface Water.

**Outputs:**
- The current suitability surface (0–1).
- Divergence: climate suitability minus observed NDVI rescaled to 0–1 (`--imagery sentinel2`).
- The NDVI trend (`--imagery landsat`).
- Calibration anchor scores, with alerts for origin and production anchors below their floors.
- Agreement with GAEZ v5 (`--gaez`): r, mean difference and mean absolute difference, against its suitability index and against its climate-only layer (fc0).
- Planned: stress onset dates, a reported confidence surface.

**Key design note:** The divergence surface is meant to be Describe's most valuable output. Where imagery shows decline before the climate score does, farmers may already be adapting. Where imagery shows growth where the climate score says the crop can't grow, local microclimates or adapted varieties may explain the gap. Both are worth a look.

### Phase 2: Predict

**Question:** Where is this heading, under which scenarios?

**Inputs:**
- The crop profile, as in Describe.
- WorldClim 2.1's CMIP6 downscaled monthly projections:
  - two scenarios: SSP2-4.5 and SSP5-8.5;
  - three periods: 2021–2040, 2041–2060 and 2081–2100;
  - the mean of five models by default (`--gcm` for your own choice).
- Radiation, wind and humidity are held at the 1970–2000 normals, each period with its own temperatures.

**Outputs:**
- Projected suitability for each scenario and period.
- The `climate:` line, naming the models.
- Planned: confidence from the spread between models; a scenario comparison surface.

**Key design note:** The projections are WorldClim's own downscaling, on the baseline's 10′ grid, so current and future compare cell for cell. Each model is read on its own and the models are then averaged, so a derived variable such as dry months can come out fractional. The results are for regional planning, not field measurements. Downscaling with terrain (e.g. Copernicus DEM) is planned.

### Phase 3: Prescribe

**Question:** What should people consider doing?

**Implemented:**
- `PrescribePhaseRunner` computes the signed change in suitability (projected − current), cell by cell, for each scenario and period.
- `GainZoneDetector` marks opportunity zones: cells below 0.3 now whose suitability rises by more than 0.1. It outputs one mask for each scenario and period.
  - Confidence is `"low"` (projections only) or `"medium"` (the Landsat trend in the zone's own cells agrees, greening for an opportunity zone and browning for a loss zone, by the trend rule below; `core/opportunity/zone_confidence.py`). Zones of one run can differ. The Sentinel-2 divergence is not counted: it is the score minus (NDVI + 1) / 2, negative wherever a crop scores low, and over Ethiopia its median was −0.38 to −0.60 for all seven crops (67–100% of cells negative, December 2026), so it agreed with every opportunity zone and no loss zone. The region-wide medians used before December 2026 gave every zone of a run the same answer. Over Ethiopia every coffee zone stays low (December 25, 2026): the opportunity zones' cells browned (median −0.0005 NDVI a year) and the loss zones' greened (+0.0003 to +0.0008).
  - **What "agrees" means is a choice** (`--trend-rule`; `core/opportunity/trend_rules.py`). No source sets a rule for this use, and which one reads the ground best is for observations from the ground to say; none are collected yet. Until then each rule is offered and what each costs is measured (below):
    - `sign` (the only rule before December 26, 2026, and the default until December 31): the median of the per-cell slopes over the zone's cells, on the score's cells, points the zone's way.
    - `size`: that median is also larger than the floor, the difference between the zone's median slope under the region's own sensor fit and under Roy et al.'s line. A trend smaller than what the choice of correction moves it by could be the correction (Imagery Downloads below).
    - `significance` (the default since December 31, 2026): the zone's yearly series has a Mann-Kendall trend its way at `--trend-alpha` (5% by default, the convention; a Groundshift choice, no source sets it here). The series is each year's median, over the zone's cells, of each cell's NDVI less the cell's own mean, so a cell missing a year does not move the median. The test is Hamed and Rao's (1998), corrected for autocorrelation, with two measured departures from the paper (`core/imagery/mann_kendall.py`).
    - `both`: size and significance.
  - Size and significance read each year's NDVI, which the Landsat download keeps under every sensor correction the region can fit (`landsat_ndvi_years_{region}.tif`). A run without that file, or for `size` and `both` without the region fit or Roy et al.'s line, is refused, naming the command that makes it. So is a run under the default with a download from before December 26, 2026, and its refusal also names `--trend-rule sign`, which reads the trend alone. Each zone's line prints what its cells showed: the trend, and where read, the floor and the test's p.
  - **What each rule costs.** `python -m scripts.check_trend_rules --crop coffee --region ethiopia` measures each rule on a crop's real zones. It took about 3 minutes for coffee and 27–44 for maize, most of it maize's water balance. It reports the rule's chance rate: how often it says "agrees" when every cell's years are shuffled the same way, 1,000 times, the floor kept at its real value. It also reports the rule's answer under each sensor correction. Over Ethiopia, every crop, 78 zones with cells (December 26, 2026):

    | Rule | Chance, by zone | Agreed: region fit (default) | Roy et al. | as delivered | Answer turned with the correction |
    |---|---|---|---|---|---|
    | sign | 47.6–52.9% | 27 zones | 39 | 39 | 18 zones |
    | size | 0.7–23.1% | 6 | 24 | 32 | 26 |
    | significance | 1.2–3.5% | 7 | 21 | 25 | 18 |
    | both | 0.7–2.7% | 6 | 20 | 25 | 19 |

    Under the region fit, no rule agreed in any coffee or tea zone. Sign agreed in 6 zones each of cacao, maize and wheat; of those, only maize's 2081–2100 SSP5-8.5 opportunity zone passed the test (p 0.045), and none passed the size rule. Wine grape had 4 zones agreeing by every rule under every correction, and olive 2.
    - Sign is a coin: on shuffled years it agreed about half the time in every zone of every crop, so a zone with no trend at all is "medium" half the time.
    - Size's chance rate is held nowhere (0.7–23.1%): its floor measures the correction, not how much the years scatter.
    - Significance's stays near 2.5%, the half of a two-sided 5% test that falls on the zone's side.
    - The correction moves the answer more than the rule does. Each strict rule agreed in 6–7 zones under the region fit, 20–24 under Roy et al.'s line and 25–32 as delivered, the corrections that leave more of the sensor step's false greening (Imagery Downloads below).
    - Shuffling also removes any autocorrelation, so these chance rates are the least each rule's can be. On simulated 39-year series with a lag-1 autocorrelation of 0.6, the test called 17% trended either way (`--simulate`).

    The default is `significance` since December 31, 2026 (`DEFAULT_TREND_RULE`), the only rule whose chance rate held where it is set. That is a Groundshift choice: these measurements say what each rule costs, not which reads the ground best, and observations from the ground may overturn it.
  - The 0.3 and 0.1 cuts are Groundshift's own choice, not taken from a source, and every report prints them.
- `LossZoneDetector` is the mirror: cells at 0.3 or more now whose suitability falls by more than 0.1, with the same tiers and rules, the Landsat trend browning.
- **Prescribe reads imagery only with `--imagery`** (`run_prescribe`). Without it every zone is "low", the CMIP6 signal alone; with it the report names the imagery files and says what the confidence counts. `scripts/export_emerging.py` takes the same `--imagery`, `--trend-rule` and `--trend-alpha`. Its JSON names the files under `imagery` and the rule under `trend_rule` and `trend_alpha`, and gives each zone what its cells showed under `trend`.
- **Alternative crops** (`core/opportunity/alternatives.py`). Every other crop is scored on the run's projections, under the run's water regime and input level. It is ranked by its mean projected score over each loss zone's cells: one column per scenario and period, ranked by the average of the columns. The crop itself is printed on the same zones for reference.
  - Cells a crop has no score for are left out of its mean, and the value is flagged. A projection with no loss zone has no value, and with no loss zone at all nothing is scored.
  - Each crop is named with its method (climate limits, GAEZ v4 crop cycles, GAEZ v4 perennial). The scores all run 0–1 but are not the same scale, and the report says so.
  - A crop whose data or settings fail (e.g. GAEZ's agro-climatic tables not downloaded) is named with the reason, and the rest are ranked.
  - **Each crop is scored on a zone's cells alone** (`core/envelope/cells_only.py`), the other cells' months made missing. Every cell is scored on its own months, so the zone's cells score exactly as on the whole grid. The seasons skip a cell with a missing month.
  - Measured on coffee in Ethiopia (December 23, 2026): the table was identical to scoring the whole grid, and the run took 5 min 47 s instead of 58 min 38 s, and 4 min 4 s once the seasons and climate models ran side by side (Performance Considerations). Prescribe took 26.5 s before alternatives were scored. Maize's and wheat's daily crop water balance (`crop_water.py`) is most of the time, about 3.5 and 1.5 minutes per projection over the whole region.
  - `TransitionRecommender` (the Jaccard overlap of the profiles' `thresholds`) now serves only the API's `/transitions`, which has no region or climate to score crops on. It compares wheat, maize, cacao and coffee on annual rainfall (and wheat's frost index) alone.
- All three are wired into `run_prescribe`. The CLI prints opportunity and loss zone counts for each scenario and period, then the alternatives table.
- Prescribe ends with **context, not scored**. For each country the region is named for (`region_countries`), it gives the share of adults who think it likely they could lose their home or land against their will (Prindex round two, 2023–2024; `core/context/land_tenure.py`).
  - The national share is the PRINDEX_WT-weighted share of adults 18 and over who answer likely or very likely for at least one property. "Don't know" answers count among all adults.
  - Computed that way, the microdata give Prindex's published 23% for 108 countries (with PRINDEX_WT_global) and 19% for Madagascar.
  - It is national, covers all property and not farmland only, and is CC BY-NC 4.0.

**Planned:**
- Plugin modifier surfaces, once a plugin ships.
- Loss zones with severity tiers, ranked by onset.
- Transition recommendations that account for soil, water and infrastructure.
- Where growers from losing zones could find viable land with infrastructure. This needs infrastructure data whose coverage is known; OpenStreetMap's facility coverage was not.
- Dated, versioned zone exports. Today `export_emerging.py` writes `data/results/emerging/{crop}_{region}.json` and overwrites it.
- Emergence criteria per crop, and a persistence rule: a zone would have to hold its tier for several runs before being reported, so that cloud-contaminated imagery cannot make it flicker.

| Confidence tier | Signals required | Status |
|---|---|---|
| Medium | Projections + the Landsat trend in the zone's own cells agree | ✓ Implemented (prescribe with `--imagery landsat`) |
| Low | Projections only | ✓ Implemented |
| High | Medium + a second, sound observational test | Not reached: the Sentinel-2 divergence was that test and is not counted (below) |

**Key design note on delivery:** Prescribe is only as useful as its delivery. GIS teams get GeoTIFF and GeoPackage files (`--out`, `outputs/gis.py`), which QGIS and ArcGIS Pro open natively, so they can work in the tools they already use. `report.txt` is the report as printed. Simplified reports for farmer organisations are planned. Groundshift does not make decisions: it surfaces information that supports better ones.

---

## Data Architecture

### Storage today

Everything is files on disk:
- **Downloaded data** lives under `data/`, which is gitignored. Each ingest script states where its files go and what their licence allows; data that may not be redistributed is never committed.
- **Results** go where the user asks (`--out`). Zone JSON for the API goes under `data/results/emerging/`, and MBTiles packages under `data/mbtiles/`.
- **Anchor scores** are printed in the report and written to the GeoPackage with `--out`.
- **CI fixtures** that may be redistributed (CRU TS clips, ETOPO1) are committed under `tests/fixtures/`.

Every output names its data and models, so a file copied elsewhere stays traceable.

### Planned: a run database

The schema below is the design for recording runs, surfaces, plugin modifiers, emerging zones and anchor scores in PostgreSQL with PostGIS (EPSG:4326, GIST indexes). None of it is built.

```sql
-- pipeline_runs: every analysis run is recorded here first.
-- All other tables reference run_id back to this one.
-- git_sha ensures outputs are reproducible and auditable.
CREATE TABLE pipeline_runs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    crop_id         TEXT NOT NULL,
    region_id       TEXT NOT NULL,
    phases          TEXT[] NOT NULL,            -- ['describe'] | ['predict'] | ['all']
    scenarios       TEXT[],                     -- ['ssp245', 'ssp585']
    horizons        INTEGER[],                  -- [2040, 2060, 2100]
    plugins_active  TEXT[] NOT NULL,            -- plugin_ids that ran
    git_sha         TEXT,                       -- repo commit at time of run
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ,
    status          TEXT NOT NULL DEFAULT 'running',  -- running | complete | failed
    error           TEXT                        -- populated on failure
);

-- suitability_surfaces: aggregate suitability scores only — one row per
-- spatial cell per run. No plugin_id here — this is the core output after
-- all plugin modifiers have been applied. Per-plugin breakdowns live in
-- plugin_modifiers. The distinction: this table answers "what is the score",
-- plugin_modifiers answers "why".
CREATE TABLE suitability_surfaces (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES pipeline_runs(id),
    crop_id         TEXT NOT NULL,
    region_id       TEXT NOT NULL,
    phase           TEXT NOT NULL,              -- describe | predict | prescribe
    scenario        TEXT,                       -- ssp245 | ssp585 | null for describe
    horizon         INTEGER,                    -- 2040 | 2060 | 2100 | null for describe
    score           NUMERIC(5,4) NOT NULL,      -- aggregate score, post-plugin-modifiers
    confidence      NUMERIC(5,4) NOT NULL,
    geom            GEOMETRY(POLYGON, 4326),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX ON suitability_surfaces USING GIST (geom);
CREATE INDEX ON suitability_surfaces (run_id, crop_id, region_id, phase, scenario, horizon);

-- plugin_modifiers: per-plugin modifier values that contributed to a surface score.
-- Join to suitability_surfaces via surface_id to understand what drove the aggregate.
CREATE TABLE plugin_modifiers (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES pipeline_runs(id),
    surface_id      UUID NOT NULL REFERENCES suitability_surfaces(id),
    plugin_id       TEXT NOT NULL,
    modifier_value  NUMERIC(5,4) NOT NULL,      -- factor [0.0, 1.0]
    confidence      NUMERIC(5,4) NOT NULL,
    geom            GEOMETRY(POLYGON, 4326),
    metadata        JSONB
);

CREATE INDEX ON plugin_modifiers (surface_id, plugin_id);

-- emerging_regions: pipeline-detected opportunity zones. Never manually authored.
-- Each row is a snapshot from one run. Rows are never deleted —
-- the full history of when zones appeared, strengthened, or dropped is preserved.
CREATE TABLE emerging_regions (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id               UUID NOT NULL REFERENCES pipeline_runs(id),
    crop_id              TEXT NOT NULL,
    detected_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    confidence_tier      TEXT NOT NULL,          -- medium | low
    suitability_score    NUMERIC(5,4) NOT NULL,
    aggregate_confidence NUMERIC(5,4) NOT NULL,
    trend_years          INTEGER,
    signals_agreeing     JSONB NOT NULL,         -- {cmip6: true, sentinel2: true, landsat: true, plugins: [...]}
    infrastructure_score NUMERIC(5,4),           -- planned; no infrastructure source yet
    geom                 GEOMETRY(POLYGON, 4326) NOT NULL,
    exported_geojson     TEXT                    -- S3 path of the dated GeoJSON export
);

CREATE INDEX ON emerging_regions USING GIST (geom);
CREATE INDEX ON emerging_regions (crop_id, detected_at, confidence_tier);

-- calibration_anchors: permanent historical reference points loaded from crop profiles.
-- Never pipeline-generated. Never deleted.
CREATE TABLE calibration_anchors (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    crop_id         TEXT NOT NULL,
    anchor_id       TEXT NOT NULL,              -- matches id in crop profile YAML
    name            TEXT NOT NULL,
    role            TEXT NOT NULL,              -- origin_center | production_reference | stress_reference
    notes           TEXT,
    geom            GEOMETRY(POLYGON, 4326) NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- calibration_anchor_scores: suitability score recorded at every pipeline run.
-- Never shrinks. The long-term scientific record and model health monitor.
CREATE TABLE calibration_anchor_scores (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id          UUID NOT NULL REFERENCES pipeline_runs(id),
    anchor_id       UUID NOT NULL REFERENCES calibration_anchors(id),
    score           NUMERIC(5,4) NOT NULL,
    confidence      NUMERIC(5,4) NOT NULL,
    expected_min    NUMERIC(5,4),               -- null for stress_reference anchors
    alert_triggered BOOLEAN DEFAULT FALSE,
    recorded_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX ON calibration_anchor_scores (anchor_id, recorded_at);
```

### Region Name Resolution

The CLI and pipeline take named regions (`--region ethiopia`), not raw coordinates. `groundshift/regions/resolver.py` holds them in code. `_REGISTRY` maps each id to a `BoundingBox`, and `_COUNTRIES` names the countries a region is named for; national context, such as land tenure, is given for those countries only.

| Region | Box | Countries |
|---|---|---|
| `ethiopia` | 33–48°E, 3–15°N | Ethiopia |
| `colombia` | 79–67°W, 4°S–13°N | Colombia |
| `central_america` | 92–77°W, 7–18°N | Belize, Guatemala, Honduras, El Salvador, Nicaragua, Costa Rica, Panama |

`resolve_region(region_id)` returns the box, or raises `UnknownRegionError`. `region_ids()` lists the regions, and `groundshift list` prints them. The boxes are generous: they reach into neighbouring countries (Ethiopia's into Kenya and Sudan, Central America's into southern Mexico), so that suitability at the edges is seen. To add a region, add it to both dictionaries. Arbitrary boxes (`--bbox`) are planned.

---

### Raster Storage

Rasters are files under `data/`, as each ingest script downloads them: GeoTIFF for WorldClim, GAEZ, Monfreda and imagery, and NetCDF for ERA5. Cloud-Optimized GeoTIFFs in cloud storage, and PostGIS rasters for derived surfaces, are planned.

### Imagery Downloads

`scripts/ingest/download_sentinel2.py` and `download_landsat.py` write one GeoTIFF per region on the region's 0.1° cells, with how it was made in its tags:
- Sentinel-2: NDVI from each cell's median red and median near-infrared over one calendar year (2023 by default), from Element 84's Earth Search catalogue on AWS (free, no account).
- Landsat: the per-cell OLS slope of yearly NDVI from 1985 to the end year (2023 by default), each year the median of its scenes' NDVI, from Microsoft's Planetary Computer (free, no account; its files are signed with an anonymous token that lasts about an hour, fetched again before it runs out). Earth Search lists the same Landsat scenes but links them to USGS's requester-pays bucket, which refuses anonymous reads (December 2026). Each year's scenes are kept in `data/landsat/years/`, cell by cell with their sensor (Ethiopia: 0.4 MB for 1985, 8 MB for 2023, 131 MB in all): a stopped run resumes, a run under other settings reads the year again, and the sensors can be compared without reading them again. Beside the trend, `landsat_ndvi_years_{region}.tif` keeps each year's NDVI under every sensor correction the region can fit (bands named "region 1985" and so on), for the zone trend rules that read years (Phase 3 above). A correction that cannot be fitted is left out and its tag says why. For Ethiopia it is 8.4 MB, 117 bands (three corrections, 39 years). Every year covers at least 95% of the region's cells except 1985 (80%).

A scene's cell value is the mean reflectance of its clear pixels (`core/imagery/scene_reader.py`), after the catalog's own cloud limit (20% for Sentinel-2, 30% for Landsat). For Sentinel-2, clear means ESA's scene classes 4, 5 and 6 (vegetation, not vegetated, water; SentiWiki, "S2 Processing", Table 3), leaving out no data, defects, cast and cloud shadows, unclassified, clouds, cirrus and snow. For Landsat it means none of QA_PIXEL's bits 0–5 set: fill, dilated cloud, cirrus, cloud, cloud shadow, snow (USGS, Landsat 8-9 Collection 2 Level 2 Science Product Guide, LSDS-1619 v6.0, Table 6-2; Landsat 4-7, LSDS-1618 v4.0, Table 5-5). USGS's own clear bit is unset over water, which counts as clear here, as it does for Sentinel-2.

Reflectance. Landsat's is DN × 0.0000275 − 0.2, valid for DN 7273–43636 (reflectance 0 to 1), the same for TM, ETM+ and OLI (LSDS-1619 Table 6-1, LSDS-1618 Table 5-1); values outside are left out. Sentinel-2's is DN / 10000. Earth Search's items give an offset of −0.1, ESA's −1000 from processing baseline 04.00 (January 2022), but its pixels have it applied already: a 2019 scene of tile 37NCJ, before the offset, and 2021 and 2023 scenes have the same values (vegetation's red DN medians 842, 893 and 689), as the eoreader project found (github.com/sertit/eoreader/discussions/120). Applied again, the offset gave cells an NDVI of 1.39. Both downloads refuse to write NDVI beyond −1..1.

Overviews. Reading every pixel is out of reach (a year of Sentinel-2 over Ethiopia is 15,077 scenes of 120 million pixels a band), so each layer is read at an overview of its cloud-optimised GeoTIFF: Sentinel-2's bands at ×16 and its scene classes at ×8 (160 m pixels), Landsat's bands and QA_PIXEL at ×16 (480 m), about 0.6 MB a scene. The mask is then approximate: a quality overview is one pixel's flag (sampled), while a reflectance overview mixes the pixels around it (Landsat's are their mean, Sentinel-2's a smoothing kernel), so a cloud's edge can leak into pixels flagged clear. `python -m scripts.check_imagery_mask sentinel2 --also-overview 8 --also-grow 1` (and `landsat --also-overview 32 --also-grow 1`) measures it against masking every full-resolution pixel by its own flag. Each scene's cell NDVI, December 25, 2026, three scenes a sensor (Sentinel-2: 2023, 8–15% cloud; Landsat: Landsat 8 2023, Landsat 7 2015, Landsat 5 2000, 20–27% cloud):

| Difference from full-resolution masking | All cells, typical | All cells, 95th percentile | Cloudy cells, typical |
|---|---|---|---|
| Sentinel-2, as downloaded (×16) | 0.001–0.002 | 0.009–0.014 | 0.004–0.008 |
| Sentinel-2, ×8 | 0.0006–0.0012 | 0.005–0.008 | 0.0017–0.0024 |
| Sentinel-2, no mask | 0.005–0.013 | 0.23–0.47 | 0.11–0.26 |
| Landsat, as downloaded (×16) | 0.002–0.009 | 0.027–0.051 | 0.008–0.020 |
| Landsat, ×32 | 0.003–0.024 | 0.049–0.153 | 0.013–0.051 |
| Landsat, no mask | 0.024–0.165 | 0.53–0.61 | 0.21–0.31 |

"Cloudy cells" are those under 90% clear pixels; typical is the median. Sentinel-2 at ×8 is closer still but reads four times the data. Leaving out the pixels beside clouds (`--also-grow 1`) lowered Landsat's worst cells (Landsat 7: 0.33 to 0.13) but raised its typical difference in all three scenes and lost 30–44 cells a scene; on Sentinel-2 it raised the 95th percentile and the worst cell in all three. So it is not done. The year's median damps what is left.

Scenes are read 16 at a time, each warped onto the cells one at a time (rasterio 1.5.0 warned of an array without georeferencing once in about 700 threaded warps), and a file's header is fetched in one request. A request that takes over 60 s (15 s to connect) fails and the scene is tried again, three times in all; then the run stops naming it. A scene whose links are not all https is set aside before reading, counted, and named in the file's `set_aside` tag: Earth Search links a few re-catalogued Sentinel-2 scenes to the requester-pays JP2 bucket (`s3://sentinel-s2-l2a`), which anonymous reads cannot open. A scene the catalog lists but whose file the store does not hold readable is left out and named in the `missing` tag: at once for 404 Not Found, after three tries for a file that is not a GeoTIFF. Over Ethiopia in 2022, 43 of 3,171 scenes were missing (December 2026): Planetary Computer answered 404 for the red and near-infrared files of 3, among them `LC09_L2SP_171058_20221121`, and held an HTML page of about 14 KB in place of one or two bands of the other 40 (red, near-infrared or `QA_PIXEL`; the scene's other files are GeoTIFFs). No other year had any.

Over Ethiopia (December 25, 2026), Sentinel-2's 2023 took 28 minutes (15,077 scenes found, 19 set aside, 15,058 read in 1,391 s) and Landsat's 1985–2023 about two hours (67,922 scenes read, 43 missing).

Landsat's sensors. TM (Landsat 4 and 5), ETM+ (Landsat 7) and OLI (Landsat 8 and 9) read NDVI differently: their bands differ (Roy et al. 2016, *Remote Sensing of Environment* 185:57–70), and Collection 2 corrects the atmosphere with LEDAPS for TM and ETM+ and LaSRC for OLI. `python -m scripts.check_landsat_sensors ethiopia` compares them on the kept scenes, each sensor's median NDVI in every cell and month both saw (two scenes or more each). Within a month, not over the year: Landsat 7 began imaging in July 1999, after Ethiopia's main rains, and over that year its median read 0.109 above TM's on the same cells, within a month 0.021. Over Ethiopia, December 25, 2026:

| Sensors | Years | Cell-months | Later minus earlier, mean | r |
|---|---|---|---|---|
| TM, ETM+ | 1999 (ETM+ from July) | 3,513 | +0.021 | |
| TM, ETM+ | 2000–2002, 2008 | 41,759 | −0.001 to +0.007 | |
| TM, ETM+ | 2009–2011 | 21,629 | +0.013, +0.016, +0.034 (Landsat 5 ageing) | |
| TM, ETM+ | all, least squares ETM+ = −0.0050 + 1.0578 TM | 66,901 | | 0.963 |
| ETM+, OLI | 2013–2018 | 409,501 | +0.035 to +0.037 every year | |
| ETM+, OLI | 2019–2021 | 198,529 | +0.033, +0.028, +0.025 (Landsat 7's orbit drifting) | |
| ETM+, OLI | 2013–2021, least squares OLI = 0.0338 + 0.9975 ETM+ | 608,030 | | 0.978 |

Roy et al.'s ETM+ to OLI transform (Table 3, least squares 0.0235 + 0.9723 x) predicts about half the step seen: their data, the conterminous US in 2013–2014, were corrected by LEDAPS for both sensors. Uncorrected, the step at 2013 alone would add about +0.001 NDVI a year of false greening to the trend. `download_landsat.py --harmonize` therefore puts each scene's NDVI on the scale of the newest sensor in the run, chained TM to ETM+ to OLI, before the year's median: `region` (the default, decided with Matt) fits least-squares lines on the region's own overlap, as above, and stops, once the years are kept, if a pair of sensors shares fewer than `--min-pairs` cell-months (1,000, a Groundshift choice: Ethiopia had 66,901 and 608,030); `roy2016` uses Roy et al.'s line, with TM taken as ETM+ (they give none for TM); `none` leaves them as delivered. Values a line carries past ±1 are clipped. The file's `harmonize` and `sensors` tags name the choice and the lines (`core/imagery/landsat_sensors.py`). One line per pair cannot follow a sensor that changes with time, Landsat 5 in its last years and Landsat 7 on its drifting orbit; over Ethiopia the drift moves the ETM+ to OLI line by 0.004 at NDVI 0.4.

Each file carries the attribution its data asks for in an `attribution` tag: Sentinel-2's "Contains modified Copernicus Sentinel data [Year]" (Copernicus Sentinel data licence, rev. 1, under Delegated Regulation (EU) No 1159/2013), and for Landsat the statement of source USGS requests ("Are there any restrictions on the use or redistribution of Landsat data?": there are none).

Composites over each crop's season, and abrupt-change detection (CUSUM) for onset dates, are planned. How the engine uses the two is under Imagery Pipeline below.

### Calibration Anchor Monitoring

Every describe run scores the crop's calibration anchors, prints the scores in the report, and writes them to the GeoPackage with `--out`. Predict and prescribe do not score anchors. Each anchor has a floor by its role (`core/calibration/anchor_scorer.py`):

| Role | Floor | Rationale |
|---|---|---|
| `origin_center` | 0.70 | Should be highly suitable under current climate |
| `production_reference` | 0.60 | Active production implies viable conditions |
| `stress_reference` | None | Declining scores here *confirm* the model is working |

The floors are Groundshift's own choice; no source sets them. When an `origin_center` or `production_reference` anchor scores below its floor, the run raises an alert. The alert does not stop the run; it is printed with the anchor's score and written as `alert` in the GeoPackage. The investigator must then answer:

**Is this real climate signal, or a model error?**

That question is the most scientifically important one the platform can ask. A genuine decline in Ethiopia's suitability score is not a bug — it is one of the most significant findings the platform could produce. An anchor that never degrades in a warming world would be the real warning sign.

`stress_reference` anchors (like Central America for coffee) are scored and printed but never alert. The model should see the documented stress there, so a consistently *high* score is worth a look, but nothing flags it automatically.

**Which cells an anchor is judged on.** An anchor's box is a rectangle around a growing region. Averaged whole, it also takes in mountains, desert and forest where the crop is not grown, so known-good places alerted for reasons that had nothing to do with the crop. For example, Mendoza's box takes in the Andes. Anchors are therefore judged where the crop is grown (`core/calibration/crop_area.py`). Each box cell is weighted by its harvested area in a crop map, put on the score grid: a coarser grid sums the map's cells, and a finer grid takes its share of the cell it sits in. Profiles name their crop in the map with `monfreda_crop`.

The default map is Monfreda, Ramankutty & Foley (2008, *Global Biogeochem. Cycles* 22:GB1022): harvested area of 175 crops circa 2000 (census 1997–2003) on a 5′ grid, made by spreading census statistics over a cropland map. Its circa-2000 date sits close to the 1981–2000 baseline. It is chosen over SPAM 2010 (IFPRI, CC BY 4.0) because SPAM caps each crop's area at GAEZ v3.0's suitable area (Yu et al. 2020, *ESSD* 12:3545, Eq. 5). Weighting anchors by SPAM would partly grade the model against GAEZ's opinion. Monfreda's terms allow research, study and teaching, and forbid re-release without permission. Users download it themselves (`scripts/ingest/download_monfreda.py`, from the UC Davis copy over https), and it is never committed.

Monfreda flags the census behind each cell: county, state, interpolated from census within 2°, or national. Where the area in a box comes mostly from national statistics (area-weighted quality below 0.5, the lowest subnational category), the map can only spread a country's total over its cropland. It cannot say where in the country the crop grows, so the anchor is judged on its whole box and says so. Without the map on disk, every anchor is judged on its whole box, and the output says how to get the map. The map does not split irrigated from rain-fed land, so an irrigated anchor is weighted by all of its crop's area.

Measured on 1981–2000 when the crop map went in (December 19, 2026), each anchor on its own box (whole box → judged where grown). These scores predate the GAEZ seasons for maize, wheat, cacao and coffee and Penman-Monteith ET0; the crop sections below give later scores (for example Jimma 0.97, Karacadağ 0.72).

| Anchor | Census | Whole box → crop map |
|---|---|---|
| Mendoza (irrigated grape) | county | 0.53 → 0.79 |
| Jimma (maize) | state | 0.54 → 0.89 |
| Kericho (tea) | state | 0.65 → 0.68 |
| Rajasthan (wheat, stress reference) | county | 0.27 → 0.42 |
| Karacadağ (wheat) | state | 0.52 → 0.51 |
| Bordeaux, Punjab, Iowa, Jaén, Guadalquivir, Nordeste | county | within 0.04 |
| Central America (coffee); Darjeeling, Assam (tea); all cacao; Levant (olive) | national | whole box, unchanged |
| Sidama (coffee) | national | redrawn, below |
| Huila (coffee) | national | elevation band, below |
| Sfax (olive) | county | 0.03 → 0.00 |

Mendoza and Jimma now pass: their alerts came from the box, not the model. Sfax shows a gap in the map. Monfreda puts only 609 thousand ha of olives in all of Tunisia, and almost none between 34° and 35°N, where Sfax's dry-farmed groves are, probably because its cropland map does not count widely spaced trees on bare ground as cropland. Sfax alerts either way, because the rain-fed olive profile scores 200 mm of rain as the edge of viable.

**Published boundaries and elevation bands.** Where the crop map has only national statistics, an anchor can still be narrowed with published facts that don't come from a climate model. Its box can follow administrative zones, cited in `bbox_source`. And it can be judged only within an elevation band (`elevation_m`, cited in `elevation_source`, inclusive), using WorldClim's elevation on the score grid. With a crop map as well, the band is weighted by area. Sidama was redrawn this way in December 2026. Its old 3°×4° box ([37.0, 5.0, 40.0, 9.0]) took in the Borana plateau, the rift floor and the Bale highlands. The new box is the extent of the Sidama and Gedio (Gedeo) zones in geoBoundaries' Ethiopia ADM2 boundaries (Open Africa / Code for Ethiopia, 2016, ODbL), and the band is 991–2,263 m. That is the range of the 381 coffee points Moat et al. (2017, *Nature Plants* 3:17081) used for their models. Their coffee map was not used: it is a species-distribution model on nine WorldClim bioclimatic variables, the climate we score, masked by a Landsat forest map, so agreeing with it would be partly circular, and its data are available only on request. Measured on 1981–2000 with Hargreaves ET0, the score went from 0.32 to 0.55 (43 cells), still an alert. In those cells, rainfall below the 1,200 mm optimum, cool nights and dry months each held 30–40% of cells below 0.70, so the alert pointed at those thresholds rather than at the box. With Penman-Monteith, the default since December 2026, Sidama scores 0.61, still below 0.70; dry months now hold 21% of the cells below 0.70 (5 cells), so rainfall and cool nights lead (see **ET0** below). As GAEZ's arabica (December 24, 2026; **Coffee as GAEZ's arabica** below), Sidama scores 0.74 and passes.

Huila (Colombia) was narrowed by elevation alone, also in December 2026, to 800–2,000 m: García, Posada-Suárez & Läderach (2014, *PLoS ONE* 9(12):e113510): "Coffee plantations are found at altitudes between 800 and 2000 masl", a range for Colombia's coffee, not Huila's alone. The crop map spreads Huila's coffee over all 108 cells of its box, the Magdalena valley floor (a mean of 24.6 °C in its 37 cells below 1,000 m) and páramo above 2,500 m (11.1 °C, 16 cells) included, where no coffee grows. As GAEZ's arabica the whole box scored 0.35: 0.11 below 1,000 m, 0.68–0.75 at 1,000–2,100 m, 0.25 at 2,100–2,500 m, 0 above. Within the band it scores 0.69 (46 cells), and the profile it replaced 0.67.

---

### Field Observations

What people on the ground saw: the yardstick the satellite cannot give. It is first for telling which trend rule reads the ground best (Phase 3), and later for telling whether a zone sits where people see its crop changing. Matt agreed the shape on December 31, 2026.

- **Where they live.** They are in this repository, reviewed by pull request, at `field_observations/<region>/<contributor-id>.yaml`: one file per contributing organisation and region. Each file names its contributor, an organisation and never a person, and its licence, then lists its records (`models/field_observation.py`). `TEMPLATE.yaml` beside the region folders is the file to copy.
- **Licence.** CC BY 4.0 by default, and a contributor may name another. A licence that does not let a file be shared (anything but CC0-1.0, PDDL-1.0, CC-BY-4.0, ODC-By-1.0, CC-BY-SA-4.0 and ODbL-1.0) is refused outside `field_observations/local/`. That folder is gitignored, so such a file is read but never committed, like the WorldClim data.
- **A record.** Its crop, if it is about one, and its area, a box at least 0.1° a side. Then its years, what was seen and its cause from fixed lists, how it is known, its extent in words, the date it was recorded and its source. What can be seen: `crop_declining`, `crop_abandoned`, `crop_expanding`, `crop_switched` (with `to:`), `crop_unchanged`, `greening`, `browning`, `vegetation_unchanged`.
- **Refused, so that no farm and no person can be found.** Boxes under 0.1° (about 11 km), points and, until they can be read, administrative units. Any field the format does not have, so a name or a phone number has nowhere to go.
- **Refused otherwise.** A record with no source or no years, as an uncited threshold is refused. A box outside its region, a date in the future, years ending after the record was written, a value off a list, a duplicate id. A file outside a region's folder, which would otherwise go unread unnoticed.
- **Cause.** Any cause counts when asking whether the satellite sees what people saw. A zone is a claim about climate, though, so only the climate causes (`drought`, `heat`, `erratic_rain`, `frost`) would count for or against one. Abandonment over prices, or clearing for a road, says nothing about climate.
- **Disagreement.** It is reported, as "2 observations agree, 1 disagrees", and does not lower a zone's confidence: how reliable each kind of record is, is not known yet either.

The 0.1° side and the lists are Groundshift's own choices; no source sets them. `scripts/check_field_observations.py` checks the files and says what they hold. CI checks every committed file, and checks that the template passes as it stands and lists every choice.

**The trend rules against the records** (`python -m scripts.check_trend_rules --observations --region ethiopia`; `core/observations/rule_check.py`). Each vegetation record is judged as a zone would be. It is read on the Landsat cells whose centres fall in its box, over its own years: the yearly NDVI is cut to them and the trend fitted on them. Each rule's verdict is greening, browning or no trend, and the report counts each rule's hits, misses, wrong ways and false alarms.
- Records are read on the download's own 0.1° cells, since a box as small as the format allows always holds one 0.1° cell but may hold no 10′ cell.
- A crop record is not judged, nor a record with fewer than ten Landsat years in its span (a Groundshift choice), nor one whose box holds no cell seen in those years.

The repository's first four records come from published repeat photography (`field_observations/ethiopia/groundshift-published-studies.yaml`), each quote read in its source. They are ground evidence, not satellite studies, so the rules are not checked against the satellite itself. Run on December 31, 2026:

| Record | Photographed | Landsat median trend (region fit) | p | sign | significance |
|---|---|---|---|---|---|
| Tigray highlands, 1975–2006 (Nyssen et al. 2008) | greening | +0.0017/yr, 150 cells | 0.14 | greening | no trend |
| Des'a forest, 1975–2006 (same) | browning | +0.0018/yr, 36 cells | 0.07 | greening | no trend |
| South Wollo, 1997–2009 (Girmay Kassa et al. 2011) | greening | −0.0064/yr, 9 cells | 0.10 | browning | no trend |
| Mt. Hinda Haswa, 1997–2010 (Nyssen et al. 2014) | greening | −0.0015/yr, 3 cells | 0.23 | browning | no trend |

- **What the rules saw.** Sign and size saw 1 of the 4 changes and 3 the wrong way. Significance and both missed all 4. The directions are the same under each sensor correction.
- **Four records cannot choose a rule.** They do show that the satellite and the photographs disagree in three of the four places.
- **Possible reasons, untested:**
  - a box holds more than what was photographed (Des'a's 105,172 ha are about a quarter of its box);
  - photographs rate woody cover in the dry season, while a year's NDVI follows crops, grass and rain;
  - a span's end years tilt its trend.
- **Left out of the four:**
  - Gera (Ango et al. 2020) gives no coordinates in its text.
  - Kuraz is grey literature, mixed in direction, with periods too short to judge.
  - Simien (Jacob et al. 2017) is mixed, at sites smaller than a cell.

Nothing reads the records against the zones yet.

## API Layer

The REST API serves files the pipeline wrote; it runs no pipeline itself. It is one client among several: the QGIS plugin and any GIS read the `--out` files directly.

### Technology

**FastAPI** — async-native, automatic OpenAPI docs, Pydantic validation. Runs as a lightweight service alongside the pipeline.

### Core Endpoints

| Endpoint | Status | Description |
|---|---|---|
| `GET /api/v1/crops` | ✓ Live | List available crop profiles |
| `GET /api/v1/crops/{id}` | ✓ Live | Crop detail: the profile's `thresholds` only (not its GAEZ seasons, water balance or fc3) |
| `GET /api/v1/regions` | ✓ Live | List named regions with bounding boxes |
| `GET /api/v1/regions/{id}` | ✓ Live | Single region detail |
| `GET /api/v1/crops/{id}/emerging` | ✓ Live | Pre-computed opportunity zone results; `?region=` filter supported. Each zone carries what its file records: climate dataset and models, baseline, water regime and caveats (a file from before the last three were recorded says so) |
| `GET /api/v1/runs` | ✓ Live | List computed results; `?crop_id=` and `?region_id=` filters supported |
| `GET /api/v1/packages` | ✓ Live | List available MBTiles packages; `?crop_id=` and `?region_id=` filters. Splits file names where a known crop or registered region says (`wine_grape_central_america`); a name that could split more ways is not listed |
| `GET /api/v1/packages/{crop_id}/{region_id}` | ✓ Live | Download pre-generated MBTiles as `application/octet-stream` |
| `GET /api/v1/crops/{id}/transitions` | ✓ Live | Other crops ranked by the Jaccard overlap of their raw profiles' `thresholds`. It has no region or climate, so it is not Prescribe's ranking (see Phase 3) |
| `GET /api/v1/plugins` | ✓ Live | Known plugins (`_KNOWN_PLUGINS`), `available` when their data files are present; empty today, as no plugin ships |
| `GET /api/v1/runs/{run_id}/surfaces` | Planned | Suitability surfaces for a completed run |

**Emerging zone result storage:** Pre-computed results are written to `data/results/emerging/{crop_id}_{region_id}.json` by `scripts/export_emerging.py`. The `GET /api/v1/crops/{id}/emerging` endpoint reads those files at request time — no pipeline runs on request. Run the export script after any prescribe pipeline update to keep the API current:

```bash
python scripts/export_emerging.py --crop coffee --region ethiopia --imagery sentinel2 landsat
```

Every endpoint returns plain JSON; the packages endpoint returns the MBTiles file. GeoJSON responses, and simplified geometry for mobile bandwidth, are planned.

### Client Types

**GIS tools** are the client in use today (below).

**Web and mobile applications** are planned: the same REST API, with map tiles and simplified geometry for low bandwidth.

**Offline / CivTAK** packages are planned, downloaded in advance over any available connection. Two writers exist as library functions, but nothing calls them yet:
- **MBTiles** (`scripts/export_mbtiles.py`): a SQLite tile archive that renders offline in CivTAK and other offline map apps. It writes a zone mask (opportunity or loss) as one colour, at zoom 4 to 10 by default. Each pixel is painted from the cell it falls in, with rows even in web mercator, and nothing beyond the cells' outer edges.
- **KMZ** (`scripts/export_kmz.py`): zipped KML, CivTAK's own format. It writes one square polygon per zone cell, all one colour, with no attributes. Both read a mask in degrees with the engine's `y`/`x` coordinates or `lat`/`lon`, in either order (`groundshift/outputs/zone_mask.py`).

Both read a 2-D mask with `lat`/`lon` coordinates, while the engine's grids have `y`/`x`, so wiring them in needs that fixed first. The packages endpoint serves whatever MBTiles files are in `data/mbtiles/`.

**GIS tools (QGIS; ArcGIS Pro planned)** — people who already work in a GIS use Groundshift there. `--out` writes a run as GeoTIFF and GeoPackage with `run.json`, which lists each layer and its kind (suitability, change, opportunity, loss, divergence, trend, anchors) and carries the run's provenance. The QGIS plugin (`qgis_plugin/groundshift_qgis`) is a thin client of that contract. It asks the engine for its choices (`groundshift list --json`), runs `groundshift run ... --out` as its own program, and loads the layers styled by kind. It does no analysis and keeps no list of crops or regions. The engine runs as a separate process, with its own Python and GDAL, because QGIS has its own (Python 3.9 in QGIS 3.20). The plugin removes QGIS's `PYTHONHOME`, `PYTHONPATH`, `PROJ_LIB`, `PROJ_DATA`, `GDAL_DATA` and `GDAL_DRIVER_PATH` from the engine's environment: passed on, they stop the engine's Python from starting or point its GDAL at QGIS's PROJ data. Plugin code is linted as Python 3.9 (`per-file-target-version`); the QGIS-free parts are tested in CI, and the QGIS parts with QGIS's own Python (`tests/in_qgis`). An ArcGIS Pro toolbox would be another thin client of the same contract.

**Key rule:** The pipeline writes files. Clients read them. No pipeline code knows what kind of client will read its output.

---

## Suitability Model

This section documents the core scientific and architectural principles behind how Groundshift computes suitability. These were established through deliberate design — understanding them is essential before working on any pipeline component.

### The Envelope is the Gate

The climate envelope is not a plugin. It is the foundation of the suitability model.

The envelope answers one question: **can this crop physically exist here?** A cell where temperature, precipitation, or altitude falls outside the crop's viable range scores zero. No downstream factor can change that. The envelope defines the ceiling — plugins operate inside it.

This is not a software convenience; it is scientifically necessary. An additive modifier model would allow a cluster of positive signals (good infrastructure, low pest pressure) to push a climatically impossible zone into apparent viability. That is indefensible. The envelope is a hard gate.

```
final_score = 0.0  if  envelope_score = 0.0  (always, regardless of plugins)
final_score ≤ envelope_score  (always)
```

### Spatial Primitives

All suitability data flows as `xarray.DataArray` grids — one value per geographic cell. This applies to:

- `LayerData.data` — the raw evidence a plugin fetches
- `SuitabilityModifier` fields — factor, probability, confidence surfaces
- `SuitabilityResult` fields — the final score and confidence surfaces (the confidence is not reported yet; with no plugins it is 1 everywhere)

Every modifier surface must be on the score's grid. The scorer first puts each plugin's layer on the score's cells (`on_grid`), and the aggregator refuses a modifier whose coordinates differ (`require_same_grid`). Build a value that is the same in every cell on that grid, with `xr.full_like(envelope, 0.8)`. A 0-d DataArray also broadcasts correctly. An array with dimensions but no coordinates, such as `xr.DataArray([[0.8]])`, passes the check and then broadcasts into extra dimensions; this is a known gap in the guard.

### Plugin Threat Tiers

Plugins declare a `threat_tier` in their metadata. The tier determines how the aggregator combines their output — because different threats have categorically different effects on crop viability.

**Tier 1 — Existential**

Threats that can eliminate viability in a zone regardless of other conditions: disease outbreaks (Coffee Leaf Rust, Panama Disease, Wheat Blast), catastrophic flooding. These combine with the envelope via Liebig's Law — the most limiting factor defines the ceiling.

```
ceiling = min(envelope, existential_1, existential_2, ...)
```

**Tier 2 — Stress**

Independent stressors that reduce achievable suitability but do not individually eliminate it: minor pest pressure, frost risk, water stress. These compound multiplicatively — three moderate stresses accumulate into a meaningful reduction.

```
stress_factor = effective_1 × effective_2 × effective_3 × ...
```

**Tier 3 — Custom**

For threat types not captured by the first two tiers. Plugin author declares a `custom_weight` that controls how hard their factor hits. The weight acts as an exponent:

```
custom_factor = factor_A^weight_A × factor_B^weight_B × ...
```

Suggested weights (Groundshift's own guidance; no source sets them):

| Weight | Meaning |
|---|---|
| `0.25` | Background signal — barely moves the score |
| `0.5` | Minor factor — noticeable, doesn't dominate |
| `1.0` | Standard — equivalent to a stress-tier plugin (default) |
| `2.0` | Significant — outsized influence, use carefully |

### Probability and Confidence

Each plugin factor carries three independent dimensions:

| Field | Meaning |
|---|---|
| `factor_value` | Severity if the stressor occurs — `0.0` = catastrophic, `1.0` = no effect |
| `probability` | Likelihood the stressor occurs — `[0.0, 1.0]` |
| `confidence` | Certainty of the estimates themselves — `[0.0, 1.0]` |

`probability` and `confidence` are not the same thing. A plugin can be highly confident (`confidence=0.9`) that Coffee Leaf Rust would devastate this zone if it arrived, while the arrival probability this season is low (`probability=0.15`). Conflating them would misrepresent both the science and the uncertainty.

The aggregator converts each plugin's raw factor to an **effective factor** before tier aggregation:

```
effective_factor = 1.0 - (probability × (1.0 - factor_value))
```

| factor_value | probability | effective_factor | meaning |
|---|---|---|---|
| 0.0 | 1.0 | 0.0 | certain catastrophe |
| 0.0 | 0.1 | 0.9 | catastrophic but unlikely |
| 0.8 | 1.0 | 0.8 | certain mild stress |
| 0.8 | 0.5 | 0.9 | 50% chance of mild stress |

### Full Aggregation Formula

```
# Step 1: effective factor per plugin
eff_i = 1.0 - (probability_i × (1.0 - factor_i))

# Step 2: tier aggregation
ceiling       = min(envelope, eff_existential_1, eff_existential_2, ...)
stress_factor = eff_stress_1 × eff_stress_2 × ...
custom_factor = eff_custom_A^weight_A × eff_custom_B^weight_B × ...

# Step 3: final surface
final_score = ceiling × stress_factor × custom_factor
```

All operations are cell by cell, on DataArrays on one grid.

---

## Envelope Pipeline Step

The climate envelope is computed as an explicit pipeline step **before** `Scorer.run()` — it is not a plugin and is not registered in `PluginRegistry`.

```python
# Pseudocode for a Describe phase run
profile  = for_water_regime(load_profile_from_yaml(path), "rainfed", rainfall=None)
envelope = compute_envelope(profile, climate_source, region, time_range)
result   = scorer.run(envelope, region, time_range, profile, phase="describe")
```

`for_water_regime` applies the run's water regime and rainfall method (`--water`, `--rainfall`, `core/envelope/water.py`). `compute_envelope` refuses a profile with seasons or a water balance that has not been through it. `compute_envelope` then builds an `EnvelopeScorer` from the profile's thresholds and scores its seasons, fetching each variable from the `ClimateDataSource`, and returns the suitability surface as a `DataArray`.

### ClimateDataSource

`ClimateDataSource` is an ABC that abstracts where climate variable grids come from. Any concrete implementation provides two methods:

```python
class ClimateDataSource(ABC):
    @abstractmethod
    def fetch(
        self,
        variable: str,
        region: BoundingBox,
        time_range: TimeRange,
    ) -> xr.DataArray:
        """Return a DataArray of values for the named variable over the region."""

    @abstractmethod
    def provenance(self) -> str:
        """Name the dataset and period (or models) behind every value fetched."""
```

`provenance()` is required, not optional: a source that cannot say where its numbers come from cannot be used. Outputs print it (see Provenance).

Implementations:

| Implementation | Data | Phase | Status |
|---|---|---|---|
| `MonthlyClimateSource` + `WorldClimNormalsProvider` | WorldClim's published normals (1970–2000), `--baseline 1970-2000` | Describe, Prescribe | ✓ Complete |
| `MonthlyClimateSource` + `WorldClimHistoricalProvider` | Any period within 1960–2021, averaged from WorldClim's historical monthly weather; default 1981–2000 | Describe, Prescribe | ✓ Complete |
| `MonthlyClimateSource` + `ManifestProvider` | An organisation's own monthly GeoTIFFs, `--baseline path/to/manifest.yaml` (below) | Describe, Prescribe | ✓ Complete |
| `ERA5Source` | Recent observed climate: annual temperature, rainfall and altitude only, so only olive can run on it; period chosen at download (2015–2024 by default) and recorded in the files | Describe | ✓ Complete |
| `WorldClimFutureSource` | WorldClim 2.1 CMIP6 downscaled monthly projections (SSP, 20-year period; variables per model, chosen models averaged) | Predict, Prescribe | ✓ Complete |

Each implementation clips to the requested `BoundingBox` and returns a DataArray with `y`/`x` dims. The pipeline does not care which source it is given: swap the baseline source for `WorldClimFutureSource` and the same `compute_envelope` call produces a projected suitability surface instead of a current one. `WorldClimSource` reads WorldClim's bioclim layers directly; only its subclass `WorldClimElevationSource` is used in runs, and the bioclim reader is kept as a check in integration tests.

### Future climate: WorldClim CMIP6 downscaled projections

Predict reads WorldClim's CMIP6 projections rather than raw CMIP6 model output. WorldClim bias-corrects each model and downscales it onto the same 10′ grid as its 1970–2000 baseline. That matters for three reasons:

- **Prescribe subtracts current from future cell by cell.** Raw CMIP6 grids (~1–2°) share no coordinates with the 10′ baseline, so the subtraction would align to almost nothing. On one grid it is exact.
- **Bias correction.** Raw model temperatures can be off by degrees in a given region; WorldClim's projections are anchored to the observed baseline.
- **Static variables.** Elevation does not change with climate. `WorldClimFutureSource` reads it from the baseline, so profiles that use `altitude_m` work in every phase. (Before this, Predict raised `KeyError: 'altitude_m'` on every real profile.)

**Monthly projections, same calculators.** Predict reads each model's monthly minimum and maximum temperature and precipitation and computes the profile's variables with the same calculators as the baseline (`core/envelope/monthly.py`), so current and future are defined identically and seasonal variables (dry season, growing season) need no new projection data. Variables are computed per model, then averaged: averaging the months first would blend models whose seasons differ into a climate none of them projects. On real data this reproduces WorldClim's own future bioclim layers to within their 0.1 rounding (kept as an integration test).

`horizon_year` is the end year of a WorldClim 20-year period (2040 → 2021–2040, 2060 → 2041–2060, 2080 → 2061–2080, 2100 → 2081–2100); outputs show the period.

**Model choice.** Users choose models with `--gcm`; several are averaged, and a cell missing in any model stays NaN rather than silently representing fewer models. The default is four of the five ISIMIP3b models FAO GAEZ v5 uses (IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL) plus MIROC6 in place of GFDL-ESM4, for which WorldClim publishes no usable files (no SSP2-4.5; precipitation only for SSP5-8.5). MIROC6 has about the same climate sensitivity (~2.6 °C) as GFDL-ESM4, so the set keeps its balance rather than tilting warm; a single model is not the default because models such as UKESM1-0-LL (~5.3 °C) run hot.

### Monthly climate: pluggable providers and calculators

Some variables a crop needs, such as dry-season length or growing-season temperature, are not published ready-made, and users should be able to choose the period and dataset (for example a 1991–2020 baseline, or an organisation's own data). Both come from monthly climate:

- A **provider** (`MonthlyClimateProvider`) supplies 12 months of minimum and maximum temperature and precipitation for one dataset and period, and names them in `provenance()`. `WorldClimNormalsProvider` reads WorldClim 2.1's 1970–2000 monthly normals; `WorldClimHistoricalProvider` reads any period within 1960–2021, averaged by `download_worldclim_historical.py` from WorldClim's historical monthly weather (CRU-TS 4.06 downscaled onto the same grid).
- **Calculators** (`BIOCLIM` in `core/envelope/monthly.py`) turn the 12 months into the variables profiles score, each with its definition in words.
- `MonthlyClimateSource` joins a provider and the calculators into an ordinary `ClimateDataSource`, so the envelope, plugins and phases do not change when either is swapped. Altitude does not depend on the period and comes from `WorldClimElevationSource`; only variables listed as static may come from there, so a 1970–2000 value can never stand in for another period's.

The calculators reproduce WorldClim's published bio 1, 5, 10 and 12 exactly, checked on every 10′ land cell and kept as a real-data integration test. Two details matter: mean temperature is the mean of (tmin + tmax) / 2, not WorldClim's separately published monthly average, and quarters wrap around the year (December–January–February is a quarter); without the wrap the warmest quarter is off by up to 8 °C.

**Baseline period.** "Current" defaults to 1981–2000, FAO GAEZ v5's historical period (where we had no better basis, we follow FAO's choice); `--baseline START-END` picks another. Averaged over 1970–2000, the historical monthly data matches WorldClim's published normals closely: for monthly maximum temperature, 90% of land cells agree within about 0.1 °C (mean difference −0.002 °C); in July, 0.09% of cells differ by more than 1 °C, and the worst cells, on coasts, by up to 15 °C. In Ethiopia, 1981–2000 mean annual temperature is 0.04 °C above 1970–2000 on average, and 2001–2020 is 0.5 °C above 1981–2000.

Projections use the same calculators (see "Future climate" above).

**An organisation's own data.** `ManifestProvider` reads 36 monthly GeoTIFFs described by a manifest (dataset, period, citation, file patterns, units; all required) and is chosen with `--baseline path/to/manifest.yaml`. The data may be on any grid or CRS; it is averaged (GDAL average resampling, nodata left out) onto the grid of the WorldClim elevation it is paired with, and takes that grid's coordinates exactly. This keeps altitude, the WorldClim CMIP6 projections, GAEZ and the anchors aligned cell for cell, at the cost of detail finer than 10′; scoring on the organisation's native grid is a later step. Units are converted (K, mm/day) and checked (temperatures within −90 to 60 °C with a Kelvin hint, tmax below tmin in more than 1% of cell-months, negative or implausibly high rainfall). On real data, WorldClim's normals split 4 × 4 into 2.5′ cells average back to WorldClim exactly (integration test); WorldClim 2001–2020 reprojected to UTM 37N at 4.6 km, in K and mm/day, gives coffee in Ethiopia the same mean score (0.212) and GAEZ r 0.587 against 0.589, the small differences coming from resampling the test data twice.

**Crop-specific calculators.** Most variables are shared calculators (`core/envelope/calculators.py`), the same for every crop. A crop's Ecocrop growing season is not: its season length and limits are the crop's own. `core/envelope/ecocrop.py` builds a `Calculator` from the profile's `growing_season` block (Recocrop's planting-window method), and sources run it through `ClimateDataSource.compute(calculator, region, time_range)`: `MonthlyClimateSource` over its months; `WorldClimFutureSource` per model, then averaged, the same rule as named variables. Sources without monthly climate refuse. `compute_envelope` takes the minimum of the season score and the thresholds. The CLI prints the season's definition with every result. No shipped profile uses an Ecocrop `growing_season` today: wheat and maize moved to GAEZ's crop types in December 2026. The engine still supports it.

**Winter crops.** A profile may also carry a `winter_season` block (`core/envelope/winter.py`), GAEZ v4's test for crops that rest through winter (FAO & IIASA 2021, Model Documentation, Ch. 4 and Appendices 4-1, 4-3, 4-4). Monthly means become pseudo-daily values by linear interpolation between mid-month days (GAEZ before v4 used quadratic splines for the same step; Fischer et al. 2002). The mid-month days are each month's 15th, the days ET0 is read on. Until December 24, 2026 February's was the 14th. Moving it changed regional figures by at most two viable cells (coffee in Ethiopia, 2081–2100 under SSP5-8.5: 870 → 872), four cells of a loss zone (coffee, 2041–2060 under SSP2-4.5: 459 → 455), 0.003 in an anchor's score (coffee's Central America Pacific stress reference: 0.346 → 0.349) and 0.001 in a correlation with GAEZ. The output examples in the README and USAGE are rerun; sections here dated earlier keep the figures they were measured with. Dormancy is the days below 5 °C, counted as GAEZ counts its temperature growing periods, at most 200, so a mild month does not end a winter; GAEZ does not say how a broken winter is placed, and Groundshift takes it from the first cold day to the last. On dormancy days the mean must stay above a limit between −8 °C (oceanic, warmest minus coldest month below 20 °C) and −11 °C (continental, above 35 °C; Fischer et al. 2002, Table 3.2), interpolated linearly in between, and lowered by snow 0.11 °C per cm of depth to no lower than −22 °C (Fischer et al. 2002, Eq. 3.6; GAEZ v4 calls the limit "snow-adjusted"). Snow is GAEZ v4's snow balance (Ch. 3): precipitation falls as snow when the day's maximum is below 0 °C, melts at 5.5 mm per °C of maximum above 0, and sublimates at 0.1 (mean below 0 °C) or 0.2 (mean 0–5 °C; also used above 5 °C, where GAEZ is silent) of ET0 when the maximum is above 0. Water becomes depth at 0.26 g/cm³, the mean bulk density of prairie snow, the class of the steppe and plains wheat belts (Sturm et al. 2010, Table 3); deep maritime or alpine snow is denser and would be over-deepened. Vernalization days accumulate over dormancy plus 60 days at the Wang–Engel rate; at most VD0 means no crop, and the factor is VD⁵ / (VD50⁵ + VD⁵). Each of the crop's cycles is then scored on heat units above 0 °C after dormancy: 1 in the optimum, 0.75 at the edge of the range, 0 outside, and 0 if a post-dormancy day averages above 30 °C; the year must hold the cycle's pre days, the dormant span and its post days. The best cycle counts, and the score is the smaller of the vernalization and heat factors. When a profile has more than one season, each cell takes the best, as GAEZ v4 scores wheat (below), and the thresholds still apply on top. All of this is read from the seasonal curve, as GAEZ reads it: its temperature-profile classes are counted separately for the "increasing" and "decreasing temperature trend" of the year (Appendix 4-3), which only a seasonal curve has, and GAEZ v4 uses daily weather "in the water balance calculations" (Ch. 1). The limits are set for that curve. Tried on real days (W5E5 v2.0 daily weather, 1979–2000, tried on a parked branch in December 2026), the −8 to −11 °C limit failed 88% of Kansas winters (the median winter's coldest day is −14.7 °C, which hardened winter wheat survives), and the 30 °C rule failed most of Kansas's and Henan's springs; using daily weather would need limits set for daily weather, which GAEZ does not give. So single cold snaps and heat waves are not seen, and every output says so. A winter season may name the thermal climates GAEZ keeps it out of (`not_in`): winter wheat is grown in the subtropics and temperate zone only (Table A4-6.1), and without that it scored above 0.05 in 3.9% of Scandinavia's boreal cells, which GAEZ leaves to spring wheat. Not modelled: the rest of GAEZ's temperature-profile rules.

**GAEZ crop types.** A profile may also carry `gaez_seasons`, a list of GAEZ v4 crop types (`core/envelope/gaez_profile.py`), each scored on its temperature profile, with the numbers written in the profile from GAEZ's own tables (`GAEZv4_Appendices.xlsx` in FAO's GAEZ v4 data repository: Table A4-3.3 for the profile; Table A4-6.1 for the cycles, heat units and thermal climates). Wheat uses it for GAEZ's sub-tropical, spring and tropical highland wheat, maize for its three maize types (below). Each day of the seasonal curve falls in a 5 °C class (Table A4-3.1), marked by whether the curve is rising or falling. For every calendar (each cycle length from each start day), each constraint counts the days in its classes against three thresholds, given as fractions of the cycle, and is scored by GAEZ's Type B function: 1 at the optimum threshold, 0.75 at the sub-optimum, the same line beyond, 0 past the not-suitable threshold (Figure A4-3.1). Heat units above 0 °C are scored as in the winter test. Every day of a calendar must be above 5 °C: GAEZ matches crop cycles "with LGPt5", and its hibernating crops (the winter test) "are the only annual crop/LUTs considered for cultivation at daily average temperatures <5C" (Ch. 4). A type may also need cool nights (`min_temp_days`): tropical wheat's NDN16, the "Number of days with minimum daily temperature < 16°C" (Appendix 4-3), at least 120 for the optimum and 10 for the sub-optimum. It is counted over the year, on the seasonal curve of monthly mean minimums, and scored by Type B in days as a factor of every calendar (ours: GAEZ lists it beside LGPT05, a count over the year, and a 120-day optimum would be out of reach of a 100-day cycle). A calendar scores its lowest factor; the cell, its best calendar. GAEZ keeps each type to some thermal climates (Table 3-1, from monthly means corrected to sea level at 0.55 °C per 100 m, so altitude is read too). Sub-tropical wheat is kept out of the tropical lowland (every month above 18 °C at sea level, and an annual mean above 20 °C) but allowed in the tropical highland. The boreal (one to three months above 10 °C) and arctic (none) climates are told apart too, and a cell whose altitude is unknown (a coast the elevation data leaves out) is in no climate and is not scored. Ours: a class holds its upper bound, so the days in L1–L6 are exactly the days above 5 °C; "T trend downward" is read as a start on a falling day. Each type's water is judged by the crop water balance (below).

**Maize: GAEZ's three maize types** (December 2026). Maize is GAEZ v4's tropical lowland, tropical highland, and temperate and subtropical maize, each a `gaez_seasons` entry with its cycles, heat units and thermal climates from Table A4-6.1 and its temperature profile from Table A4-3.3, and each cell takes the best, as GAEZ v5's maize is the "best of lmze, hmze and tmze" (Table 4-3). Highland maize is two seasons, because GAEZ allows its 120- and 150-day cycles in the tropical lowland too and its longer ones only in the highland. GAEZ also matches the cycle to the temperature growing period (LGPt5, Ch. 4) and asks its first day to reach a minimum for emergence (15 °C lowland, 10 °C the others; Table A4-6.1); maize's profiles allow no day below those, so both hold already. Each type's water is judged by the crop water balance with Table A4-2.1's "Maize, tropical (grain)" or "Maize, other (grain)", and too much of it by the agro-climatic constraints (below), in place of Ecocrop's warmest-quarter temperature (dropped) and annual rainfall (kept for `--rainfall annual`). Against GAEZ v5's climate-only layer (MAIZ fc0; WorldClim 1981–2000; low inputs, rain-fed):

| Region | r before → after | Mean diff before → after | Mean abs diff before → after |
|---|---|---|---|
| Ethiopia | 0.763 → 0.864 | +0.062 → +0.021 | 0.181 → 0.123 |
| Colombia | 0.460 → 0.624 | −0.137 → +0.269 | not measured → 0.285 |
| Central America | 0.451 → 0.614 | −0.447 → +0.007 | 0.471 → 0.130 |

Before, Ecocrop's 1800 mm rainfall ceiling cut maize out of humid Central America. The Jimma / Wolega production anchor scores 0.97. Colombia now runs high, mostly where GAEZ v5 gives maize no calendar at all (Reference Benchmark, below). A regional run (describe) takes 24–65 s (December 23, 2026).

**Wheat: GAEZ's four wheat types** (December 2026). GAEZ v4's wheat is "the better of" spring wheat and its "winter, sub-tropical and tropical highland wheat" (Table 4-3), and Groundshift's is now those four, each cell taking the best: winter wheat by the winter test, the others as `gaez_seasons`, all with GAEZ's numbers. GAEZ's spring wheat, sown as temperatures rise, replaces Ecocrop's planting window, whose temperature range scored 25 °C about 0.5 and which had no heat-unit range, so that in hot humid lowlands only Ecocrop's 1600 mm rainfall ceiling kept it out: judged by the agro-climatic constraints instead, the Congo basin (CRU TS fixture) scored 0.44, against GAEZ v5's 0. GAEZ's spring wheat has heat units (120 days at 25 °C is 3000, above its 2100–2900 range) and is kept out of the tropics. Tropical highland wheat is two seasons, as highland maize is: GAEZ grows its 100–145-day cycles in the tropical lowland and the subtropics as well as the tropical highland, and its 160–190-day cycles in the tropical highland only (Table A4-6.1). Its need for cool nights (NDN16, above) is what lets it into the lowland. That is where GAEZ v5 grows central India's wheat: on our 10′ grid, 7.1 Mha of India's wheat (Monfreda et al. 2008) lies in cells we place in the tropical lowland, and GAEZ v5 rates them through its tropical wheat alone (TWHE; its spring and winter wheat are 0 there). Winter wheat is kept to the subtropics and temperate zone (above).

No type grows on permafrost. Wheat scores `frost_index`, the air frost index (DDF^0.5 / (DDF^0.5 + DDT^0.5), from monthly degree-days of freezing and thawing; Nelson and Outcalt 1987), with which GAEZ v4 classes permafrost: continuous above 0.625, discontinuous from 0.570, both "considered not suitable" for every crop (Ch. 3, Table 3-3; Ch. 4, Module II). Above 0.570 wheat scores 0. Without it GAEZ's spring wheat scored central Yakutia 0.19, where GAEZ v5 gives 0; the wheat belts of Krasnoyarsk, Kostanay, Saskatchewan, Alberta's Peace region and southern Finland have no cell above 0.570. GAEZ also counts soils with a gelic connotation as permafrost wherever they lie; soils are not read, and the caveat says so. Every type's water is judged by the crop water balance and too much of it by the agro-climatic constraints (low inputs by default), in place of Ecocrop's annual rainfall, which stays for `--rainfall annual`. Against GAEZ v5's climate-only layer (WHEA fc0; WorldClim 1981–2000; low inputs, rain-fed):

| Where | r before → after | Mean diff before → after | Mean abs diff before → after |
|---|---|---|---|
| Ethiopia (6015 cells) | 0.668 → 0.852 | +0.068 → +0.088 | 0.173 → 0.111 |
| India (68–97°E, 6–37°N; 20,755 cells) | 0.556 → 0.881 | −0.186 → −0.039 | not measured |
| 18 wheat places (box means) | 0.821 → 0.783 | −0.142 → −0.070 | 0.170 → 0.125 |

Weighted by wheat area (Monfreda et al. 2008), India went from 0.31 to 0.46 (GAEZ v5: 0.65), and from 0.21 to 0.53 (0.60) in the cells we place in the tropical lowland. Among the places: Malwa from 0.23 to 0.55 (GAEZ v5: 0.62), Maharashtra from 0.37 to 0.59 (0.60), Rajasthan from 0.03 to 0.18 (0.19), the Punjab from 0.25 to 0.34 (0.54), the Pampas from 0.86 to 1.00 (1.00), Saskatchewan from 0.56 to 0.68 (0.95), Poltava from 0.69 to 0.76 (0.75); Montana fell from 0.52 to 0.47 (0.58). The 18 places' correlation falls because the East African highlands rise past GAEZ v5: Arsi from 0.76 to 0.95 (0.75), Narok from 0.91 to 0.95 (0.83). Without those two it is 0.844 before and 0.837 after, and the mean abs diff 0.186 and 0.120. In Ethiopia (the region's box, 33–48°E, 3–15°N), 2661 cells are viable, against 3932. GAEZ v5 rates 98% of the cells that dropped out 0 (mean 0.004): nearly all are lowlands with annual means above 20 °C, where no wheat type finds a season. Weighted by wheat area the region's score rose from 0.61 to 0.69. Irrigated, the Afar lowland at Dubti went from 0.36 to 0 (no night below 16 °C; GAEZ v5's tropical wheat is 0 there too), and the Middle Awash at Werer stays 0.78. Sudan's Gezira, inside the same box, went from 0 to 0.63 irrigated, where GAEZ v5's tropical wheat temperature factor is 0. Rain-fed Ethiopia takes 26 s (describe, December 23, 2026).

**Crop water: GAEZ v4's crop water balance.** A profile may carry a `water_balance` block (`core/envelope/crop_water.py`, daily weather from `core/envelope/daily.py`), and each season names the crop type it is judged as (`water: winter wheat`). It is GAEZ v4's balance (FAO & IIASA 2021, Model Documentation, Ch. 3–4). Each day, rain and snowmelt enter a soil that holds at most Wx; the crop's need is ETm = Kc × ET0, with Kc by stage from Table A4-2.1 (Kc1 for the initial stage, rising to Kc3, held, falling to Kc5); the crop takes its whole need while the soil holds more than Wr = Wx(1 − p), and less, in proportion to the water left, below it; snow follows the winter test's snow balance. Each stage sums its ETa and ETm, and fc2 is the smaller of 1 − KyT(1 − ΣETa/ΣETm) over the cycle and the same for the worst stage with that stage's Ky. That the two are combined by the minimum is confirmed by GAEZ's worked example: every fc2 in Table A4-7.2 is the smaller of its whole-cycle and worst-stage factors (Indica rice 4: 0.88 and 0.95, fc2 0.88). fc2 is rain-fed relative yield: 1 is no loss to drought. Before sowing, the soil is GAEZ's reference balance, run year-round until a year repeats, with Table 3-4's Kc: 1.0 where every day is above 5 °C; elsewhere 0.5 rising to 1.0 over a month once the mean passes 5 °C, 0.2 from 0 to 5 °C, and 0.1 or 0 below.

Each season applies it to its own calendars and chooses the calendar on temperature and water together, as GAEZ picks "the crop calendar resulting in the highest expected (water-limited) yield" (Ch. 4). The winter season multiplies each cycle's temperature score by its fc2, and dormant days take the cold-season Kc and count in no stage. A GAEZ crop type multiplies its temperature-profile score by fc2, computed for starts every 5 days and interpolated between. An Ecocrop season takes the smaller of its window score and fc2, as Ecocrop combines its own factors. Wheat's winter season takes GAEZ's winter-wheat parameters; its spring, sub-tropical and tropical highland seasons take the spring-wheat set, since Table A4-2.1 gives only those two: sub-tropical cultivars share spring wheat's photosynthesis curve (Table A4-6.1), and tropical highland cultivars are sown and grown without a dormancy, as spring wheat is.

The choices and deviations, each also stated in the profile:

- **Soil: 100 mm**, GAEZ's reference balance ("effective soil depth D of 1m and a soil water holding capacity Smax of 100 mm", Ch. 3). GAEZ's crop yields instead run "8 different levels of soil water holding capacity" and take each cell's from its soil; Groundshift judges climate alone. The profile can set another value.
- **p** is FAO-56's (Allen et al. 1998, Table 22: 0.55 for spring and winter wheat), adjusted for the day's crop demand as FAO-56 adjusts it (0.04 per mm below 5 mm/day, within 0.1–0.8). GAEZ gives each crop a "soil water depletion factor group" (wheat: 6, Table A4-6.1) but publishes no table of the groups.
- **Kc** is Table A4-2.1's as written. GAEZ adapts it "to local conditions in terms of rainfall distribution, average relative humidity and wind" (Ch. 4); Groundshift does not.
- **The reference Kc starts at 0.5**, as Table 3-4 says; the text (Ch. 3, p. 27) says 0.4. The rise starts on the first warm day, where the table holds 0.5 until the growing period starts.
- **The soil before sowing** is the reference crop's, a reading of "as described also in Module I, with the difference of being LUT-specific" (Ch. 4); GAEZ does not say more.
- **Rain is spread evenly over each month's days**, as GAEZ before v4 spread its monthly data; GAEZ v4 uses daily weather.

**How rain-fed runs judge water.** `--rainfall balance` (the default for a profile with a water balance) or `--rainfall annual` (the profile's rainfall limits as written, the default for every other profile). The balance judges too little water, so it replaces the lower side of every rainfall total (annual, or an Ecocrop season's): with both, a shortfall would count twice, and `compute_envelope` refuses a profile that does that, so every run goes through `for_water_regime`. Too much rain brings disease and waterlogging, which the balance cannot see. A profile with agro-climatic constraints (maize) judges it by them (below), and the run drops both sides of its rainfall totals; `compute_envelope` refuses a profile that judges too much rain twice as well. A profile with a balance but without them keeps the upper side: wheat, before it took the constraints, scored 0.11 in the Amazon without it. `--rainfall annual` drops the balance and the constraints together, since the rainfall limits judge both sides. Other water limits stay whole, since dry months can mean a crop's need for a dry season, not drought. The QGIS plugin offers the same choices, and the input level.

**Measured on wheat** when the water balance went in (December 2026), before GAEZ's four wheat types and before Penman-Monteith, so with Hargreaves ET0 (WorldClim 1981–2000; GAEZ v5 rain-fed, low input, AgERA5):

| Place | Water balance | Ecocrop annual rainfall | GAEZ v5 climate-only (FC0) | GAEZ v5 moisture (FC2) |
|---|---|---|---|---|
| Kansas | 0.74 | 0.81 | 0.91 | 0.93 |
| Beauce | 0.77 | 0.73 | 0.93 | 1.00 |
| Poltava | 0.69 | 0.49 | 0.75 | 0.75 |
| Karacadağ | 0.72 | 0.57 | 0.80 | 0.82 |
| NE Syria | 0.61 | 0.13 | 0.76 | 0.77 |
| Saskatchewan | 0.56 | 0.21 | 0.95 | 0.95 |
| Montana | 0.52 | 0.17 | 0.58 | 0.62 |
| Henan | 0.43 | 0.78 | 0.84 | 0.87 |
| WA wheatbelt | 0.97 | 0.37 | 0.84 | 0.85 |
| Morocco (Saïss) | 0.81 | 0.32 | 0.94 | 0.95 |
| Andalusia | 0.98 | 0.57 | 0.96 | 0.96 |
| Pampas | 0.86 | 0.86 | 1.00 | 1.00 |
Across 16 wheat places (these, Arsi, Kenya's Narok, the Punjab and Rajasthan), agreement with GAEZ's climate-only layer rose from r = 0.43 to 0.82 and the mean difference fell from 0.29 to 0.15; with its moisture factor, from r = 0.52 to 0.83. In Ethiopia, r with GAEZ v5's suitability went from 0.570 to 0.591, with its climate-only layer from 0.641 to 0.668. The winter-rain lands gain most: the Mediterranean, Anatolia and Western Australia get little rain a year, but in the season wheat grows. Henan goes the other way: its 650 mm pass Ecocrop's annual test, but most falls in the July–August monsoon between harvest and sowing, so rain-fed winter wheat is short of water there.

At that point the balance ran about 0.12 below GAEZ's climate-only layer on average. With the four wheat types and Penman-Monteith, the mean difference over 18 places is −0.051 (see **ET0**). The gap was not in the daily weather or the evaporation, measured three ways:

- **Even rain against real days.** On W5E5 v2.0 daily weather (1981–2000), the same balance and winter-wheat calendars were run on real days, year by year with the soil carried over, and on the same data's monthly means spread evenly. Real days gave Kansas 0.66 against 0.82 (storms run off, dry spells bite) and Henan 0.46 against 0.43. Even rain is not drier than real days; if anything, it is kinder in season.
- **Soil.** On even rain the soil seldom stores rain before sowing, so its size counts for less: at 200 mm, real days rose to 0.75 in Kansas and 0.51 in Henan while even rain did not move. On WorldClim, 200 mm raised Beauce from 0.77 to 0.96, Poltava from 0.69 to 0.91 and Karacadağ from 0.72 to 0.87, where winter rain refills the soil, and left Kansas, Henan, Saskatchewan and NE Syria unchanged.
- **Evaporation.** Against FAO-56 Penman-Monteith (WorldClim 1970–2000), Hargreaves runs low in the windy dry belts and high in the humid highlands. With the wind read as 2 m it ran 11–20% low in the dry belts (Kansas −20%, Montana −18%, WA wheatbelt −17%, NE Syria −14%, Saskatchewan, Karacadağ and Morocco −11%), within 1% in Henan and Poltava, and 13% high in Arsi; read as 10 m, as the engine now reads it (below), Kansas −13%, Montana −10%, WA wheatbelt −9%, Saskatchewan −4%, NE Syria, Karacadağ and Morocco −3%, Henan and Poltava +6%, Arsi +16%. Penman-Monteith, the default since, lowered Kansas from 0.76 to 0.69 rather than raising it; across 18 places the mean difference from GAEZ's climate-only layer went from −0.07 to −0.05.

GAEZ's higher moisture factor therefore comes from its own inputs: its soil classes, Penman-Monteith on AgERA5's own radiation, wind and humidity (Groundshift's Penman-Monteith holds WorldClim's 1970–2000 normals), locally adapted Kc, and calendars chosen year by year. Groundshift does not calibrate to it.

**Too much rain: GAEZ v4's agro-climatic constraints (fc3).** A profile with a water balance may carry an `agro_climatic_constraints` block (`core/envelope/agro_climatic.py`, December 2026), and each season names the GAEZ crop type whose losses it takes (`agro_climatic: Maize (tropical lowland cultivars)`). GAEZ v4's Module III (Ch. 5) takes from the yield what is lost as the moist growing period lengthens, to pests, diseases and weeds (b), to damaged yield formation and quality (c) and to wet fields and produce (d), and what early and late frost cost (e): fc3 = min((1 − b)(1 − c)(1 − d), 1 − e). Each season multiplies its calendars' scores by it. The losses are Appendix 5-1's, by crop type, cycle, input level (low by default, as GAEZ v5's comparison layer and most smallholders; `--inputs intermediate` or `high`) and rain-fed or irrigated. They are CC BY-NC 4.0, so they are not shipped: `python scripts/ingest/download_gaez_tables.py` fetches FAO's workbook over https into `data/gaez/` (gitignored), a run refuses with that instruction until it has, and CI uses made-up tables. The wetness indicator is GAEZ's LGPagc, from the reference balance's growing period and the "equivalent LGP" of annual rain over ET0 (Ch. 3); losses are interpolated between the middles of the tables' classes, and between the tables for a mean annual temperature above 20 °C and below 10 °C. FAO's PyAEZ settles what the documentation leaves open, and the module's docstring names each reading. Constraint 'a', rain varying from year to year, is not applied: GAEZ v4 and PyAEZ do not apply it, and GAEZ v5 does not behave as if it did. Where our growing period is 60–120 days, 'a' would take our lowland-maize fc3 from 0.50 to 0.26 in India and from 0.49 to 0.24 in Ethiopia, against GAEZ v5's 0.69 and 0.61.

Checked against GAEZ v5's own fc3 (RES02-FC3, lowland maize, low inputs, rain-fed, 1981–2000) where GAEZ v5 grows that type:

| Region | Cells | Ours | GAEZ v5 | r | Mean abs diff |
|---|---|---|---|---|---|
| Ethiopia | 2302 | 0.74 | 0.76 | 0.64 | 0.13 |
| Colombia | 2643 | 0.67 | 0.60 | 0.61 | 0.10 |
| Central America | 1649 | 0.63 | 0.69 | 0.65 | 0.10 |
| India | 11447 | 0.80 | 0.81 | 0.62 | 0.10 |

Both are highest where the growing period is 180–240 days (0.83–0.91) and fall to about 0.5 where it lasts all year. Our growing period follows GAEZ v5's (RES01-LGD: r 0.68–0.89, mean abs diff 30–42 days); in Colombia it runs 40 days short.

Wheat takes fc3 too, with GAEZ's four wheat types (above), now that its spring season is GAEZ's. GAEZ v5's own fc3 for its tropical wheat (TWHE) in India: ours 0.896, GAEZ v5's 0.898, r 0.80. In Ethiopia's wet highlands ours stays higher, because our growing period is shorter than GAEZ v5's there (Arsi 212 days against 266; Ethiopia as a whole 181 against 216): where GAEZ v5's lasts 330–365 days, our fc3 is 0.93 and GAEZ v5's 0.63.

**Perennials: cacao as GAEZ's cocoa** (December 2026). A `gaez_seasons` entry with `method: gaez_perennial` (`core/envelope/perennial.py`) is a perennial, scored over the year: "Temperature profile requirements of perennial crops refer to year-round 5⁰C temperature intervals", whose days sum to 365 (Appendix 4-3). Cacao is GAEZ v4's common and hybrid cocoa, each cell taking the better, as GAEZ v5's COCO does, with Table A4-3.10's limits ("Cococa", one set for both): no day at or below 15 °C; days at 15–20 °C, none at best and at most a sixth of the year; days above 30 °C, at most a sixth of the year at best and at most two thirds; all by Type B; heat units 7750–10950 (Table A4-6.1), which we count over the year (over 365 days the optimum is a mean of 23.3–26.7 °C; over the 300-day cycle it would be 25.8–36.5 °C); and not in the tropical highland. GAEZ limits cocoa by relative humidity too, its annual mean (0.70–0.85 best, 0.60 and 0.90 the limits) and its driest month (0.50–0.80 best, 0.40 and 0.85 the limits), scored by Type A, "used for accumulated temperature sums and for constraint related to minimum and average relative humidity levels" (Figure A4-3.1). The factor is the lowest of these, as GAEZ's fc1.

*Humidity, held.* `core/envelope/humidity.py` computes each month's relative humidity from WorldClim 2.1's vapour pressure and its minimum and maximum temperature (FAO-56 Eqs. 11, 12 and 19). WorldClim publishes vapour pressure only as 1970–2000 normals: its historical weather and its CMIP6 projections carry none. So `MonthlyClimateSource(held=...)` and `WorldClimFutureSource` serve the normals' relative humidity for every period, and the baseline and climate lines name it whenever a crop scores it. Relative humidity is held, not vapour pressure, because holding vapour pressure as the air warms would lower relative humidity by the warming alone (e° rises about 6% per °C at 25 °C). Every result says that a change in humidity is not seen. The CRU TS fixture carries CRU's vapour pressure for the offline tests.

*Water.* GAEZ publishes no crop water need for its perennials (Table A4-2.1 lists annual crops), so no cocoa water balance is run. Its rule for perennials is used instead (Ch. 4, Table 4-1): rain-fed, the harvest index falls as (min(LGP, cycle) − 90) / 180 when the growing period is shorter than 270 days, to 0 at 90 days. LGP is the reference balance's (100 mm of soil; p 0.5, PyAEZ's reference crop). Table 4-1's leaf-area adjustment acts through GAEZ's biomass model and is not applied. Too much rain is judged by Appendix 5-1's cocoa rows (300 and 330 days), whose frost rows sit under 365 days (`frost_cycle_days`), all "n.a.". Irrigated, the rule is not applied.

*Not copied.* GAEZ v5 cuts cocoa further as the dry season lengthens: its climate factor FC1 falls in steps, 1, 0.75, 0.5, then 0, from a growing period of about 325 days (its own LGD layer) to below about 250, in West Africa, where FC1 tracks LGD at r 0.79–0.81. Its documentation gives no such rule, so it is not reproduced; the profile's `not_scored` says so.

Against GAEZ v5's climate-only layer (COCO fc0; WorldClim 1981–2000; low inputs, rain-fed), weighted by where cocoa is grown (Monfreda et al. 2008), with Penman-Monteith ET0 (the default since; Hargreaves, as first measured, in brackets):

| Region | Groundshift | GAEZ v5 | r (all cells) |
|---|---|---|---|
| Côte d'Ivoire + Ghana | 0.68 (0.62; unrevised profile: 0.17) | 0.51 | 0.67 (0.72; unrevised: 0.44) |
| Nigeria + Cameroon | 0.89 (0.91) | 0.56 | 0.67 (0.75) |
| Bahia | 0.75 (0.76) | 0.62 | 0.67 (0.71) |
| Ecuador, coast | 0.62 (0.57) | 0.43 | 0.81 (0.73) |
| Colombia | 0.41 (0.42) | 0.27 | 0.75 (0.70) |
| Sulawesi | 0.72 (0.78) | 0.43 | 0.51 (0.50) |

Humidity is what keeps cocoa out of the savanna north of the belt, where the Harmattan dries the air: northern Ghana scores 0.65 without it and 0 with it (GAEZ v5: 0); Côte d'Ivoire's savanna edge, 0.81 and 0.08 (0.35). Groundshift runs above GAEZ v5 everywhere. Part of it is the dry-season step. Part is fc3 (Côte d'Ivoire + Ghana 0.94 against 0.74; Ecuador 0.82 against 0.42; Colombia 0.83 against 0.38). GAEZ v5's FC3 follows Appendix 5-1 at its own LGP (0.45 at 365 days, the table's 50% and 10% losses; 0.75 at 330–364), and our growing periods are close to its own (r 0.81–0.91 in West Africa, Bahia and Colombia; medians within 15 days in West Africa and a full year in Colombia for both; Bahia's 36 days longer, Ecuador's coast 312 days against 365). The losses are read by LGPagc, which past 210 days is the shorter of the growing period and the equivalent LGP from annual rain over ET0, so in Colombia and Sulawesi, where both growing periods are a full year, ours stays below 365 because the equivalent does. Penman-Monteith, the default since (below), narrowed that: where cocoa is grown, Hargreaves ET0 (1970–2000 normals) runs 11–48% above it with the wind read at 10 m (+21% in Côte d'Ivoire + Ghana, +48% on Ecuador's cloudy coast), which had shortened the equivalent LGP by 16–54 days. With it, fc3 fell where the growing period was already a year (Sulawesi 0.87 to 0.79, Colombia 0.89 to 0.83, Ecuador's coast 0.89 to 0.82), while the longer growing period raised Table 4-1's water factor in Côte d'Ivoire + Ghana (0.92 to 0.98) and on Ecuador's coast (0.78 to 0.90), so their scores rose. The rest, GAEZ v5's year-by-year runs on AgERA5 against our 20-year mean on WorldClim, is not measured here.

**Coffee as GAEZ's arabica** (December 2026). Coffee is GAEZ v4's arabica, a `gaez_perennial` scored over the year as cocoa is (above), with Table A4-3.10's limits for "Coffee, arabica": no day below 5 °C; days at 5–10 °C, none at best and at most a sixth of the year; days at 10–15 °C, at most a third of the year at best and at most half; days at 25–30 °C, at most a third at best and at most two thirds; none above 30 °C; all by Type B. Its driest month's relative humidity is best at 0.40–0.80 (no annual-mean limit, unlike cocoa's). Heat units are 4800–8500, 5500–8000 best (Table A4-6.1), counted over the year as cocoa's are: a mean of 13.2–23.3 °C, best 15.1–21.9 °C (over the 270-day cycle it would be 17.8–31.5 °C). It grows in the tropical lowland and highland only. Water follows Table 4-1's arabica row: rain-fed, the harvest index falls as (min(LGP, 270) − 60) / 180 when the growing period is shorter than 240 days, to 0 at 60 days. Too much rain is judged by Appendix 5-1's arabica rows (270 days), with frost under 365 days. Annual rainfall stays for `--rainfall annual`. This replaced limits from the coffee literature, FAO Ecocrop and Sys et al. (1993), whose history follows under **Each threshold cites its own source** below.

*Not scored: the dry season that sets flowering.* Arabica needs a short dry spell to flower. GAEZ does not score one; it marks down only a dry season that is too long, through Table 4-1. The Sys et al. (1993) classes the old profile scored (1–4 dry months best, as tabled by Grüter et al. 2022) would, on their long side, judge the same dryness twice alongside that rule, and with them Ethiopia's mean score halved (0.163 to 0.085), Sidama fell to 0.70 and Huila to 0.31. They are named in every coffee result (`not_scored`), not scored.

Against GAEZ v5's climate-only layer (COFA fc0, arabica; WorldClim 1981–2000; low inputs, rain-fed; Penman-Monteith ET0), all cells, December 24, 2026:

| Region | r before → after | Mean diff before → after | Mean abs diff before → after | Anchor before → after |
|---|---|---|---|---|
| Ethiopia | 0.638 → 0.826 | +0.007 → +0.052 | 0.094 → 0.074 | Sidama (origin) 0.61 → 0.74 |
| Colombia | 0.430 → 0.713 | +0.339 → −0.007 | 0.351 → 0.063 | Huila (production) 0.58 → 0.69 (elevation band, below) |
| Central America | 0.569 → 0.693 | +0.243 → −0.129 | 0.285 → 0.158 | Pacific coast (stress) 0.49 → 0.35 |

Both anchors now pass, and the stress reference falls. Scores top out near 0.82 at low inputs, as GAEZ's do: the wet season's losses (fc3) cap them. Our temperature factor agrees with GAEZ v5's FC1 where coffee is grown (Sidama 0.71 against 0.68, Huila 0.41 against 0.45). Central America runs below GAEZ v5 (−0.13): in its hot lowlands, with a mean annual temperature of 24 °C or more, GAEZ v5's arabica averages 0.15 and ours 0, which heat units above 8500 rule out. GAEZ v5's full suitability index for coffee (COF, soil and terrain included) is the better of arabica and robusta, so in Colombia and Central America it anti-correlates with GAEZ v5's own arabica layer (r −0.29 in both); `--gaez` there shows r −0.36 and −0.24 against it. In Colombia's hot lowlands (4,938 of 6,094 cells) the index averages 0.26, where GAEZ's arabica gives 0.03.

The projection changed most. Of Ethiopia's coffee area that is suitable today (Monfreda et al. 2008, which for Ethiopia only spreads national statistics over cropland), the profile it replaced scored 1% as unsuitable by 2081–2100 under SSP5-8.5 (28% lower); GAEZ's arabica scores 46% unsuitable (98% lower), and 26% under SSP2-4.5. Viable cells in the region fall from 1,710 to 872. It is warming: scored irrigated, which takes water out, the share is the same (47%). Moat et al. (2017, *Nature Plants* 3:17081; abstract read, the full text is paywalled) found that "39-59% of the current growing area could experience climatic changes that are large enough to render them unsuitable for coffee farming"; their period and scenarios are not in the abstract.

**Rain-fed and irrigated are separate runs.** `core/envelope/water.py` turns a profile into its irrigated form (`--water irrigated`): every water variable (rainfall in mm, dry months, an Ecocrop season's rainfall, the crop water balance) is dropped, temperature and frost stay, and a `not_scored` entry says water supply is not assessed. The agro-climatic constraints stay, with GAEZ's irrigated rows: irrigation does not dry a long wet season, whose pests, diseases and wet fields still cost yield. Their growing period is read from the reference balance on 100 mm of soil, as GAEZ reads it. A rain-fed run is turned into its scored form the same way, judging water by the crop water balance or by rainfall limits (above). Applying it to the profile, not to the scorer, means Describe, Predict, Prescribe and caveats need no other change. Prescribe scores the other crops it ranks under the same regime (see Phase 3). Anchors carry `water` (with a required `water_source` when irrigated) and are judged only in runs of their regime. Rain-fed is the default; `--gaez` (a rain-fed layer) is refused for irrigated runs.

**Refuse what can't be true, flag what might not be.** The profile loader (`core/envelope/yaml_loader.py`) refuses input that cannot be right: units (names end in `_c`, `_mm`, `_m`, `_months`, `_index` or `_fraction`; Fahrenheit; negative rainfall; an index or fraction outside 0–1), thresholds out of order, an optimum count of months outside 0–12, and any threshold that does not say where it came from (a citation in `threshold_sources`, or a reason under `uncited`). What might not be true runs, and `core/envelope/caveats.py` says so with every result (CLI and `export_emerging.py` JSON): uncited thresholds, limits listed under `not_scored`, optimums outside the range a variable takes anywhere on land (WorldClim 1970–2000, 60°S–84°N, checked by an integration test), each scored calculator's method caveat, and the run's ET0 caveat for every crop that reads ET0 (radiation, wind and humidity held at their normals). Requiring every value would push people to invent plausible numbers; an honest blank, said out loud, is better. The engine is variable-independent: a number nobody has published is a gap in the profile, not in the engine.

**One grid.** Nothing combines layers on different grids silently: `EnvelopeScorer` and `PrescribePhaseRunner` require identical coordinates (`core/grid.py`), because plain xarray arithmetic would keep only the cells both grids share and return an empty or patchy result without error. The check also refuses a layer whose cells nothing places: a dimension only some layers have must be named by coordinates (a monthly layer's `month` against a map), since one without them, like a bare `xr.DataArray([[0.8]])`'s `dim_0`, would broadcast into extra dimensions; and a dimension all layers share must carry coordinates in all of them or none. The aggregator checks every plugin modifier the same way, and the scorer puts each plugin's layer on the score's cells first (`on_grid`). The imagery divergence puts Sentinel-2 NDVI on the score's cells the same way before subtracting it.

**Derived variables and the settings file.** Variables beyond bioclim are defined in `climate_variables.yaml` (loaded by `core/envelope/calculators.py`), one file for every crop in a run so crops are scored on the same definitions. Every setting must be stated; sources given no settings know only the bioclim variables, so a derived variable is never computed with a definition nobody chose. Each derived definition is printed in the baseline and climate provenance lines.

**Dry months** (`dry_months`, `core/envelope/water_balance.py`) counts the months whose rainfall is below half of reference evapotranspiration (ET0). The half-ET0 threshold is the one FAO's agro-ecological zoning uses for the growing period (FAO 1996, *Agro-ecological zoning guidelines*, Soils Bulletin 73: rains become effective "once P is equal to, or exceeds, half ET"); with no better basis we follow FAO. This is a count of dry months, not FAO's full length-of-growing-period procedure, which also requires runs of at least two moist months and adds a soil moisture reserve.

**ET0** (`core/envelope/et0.py`, December 2026) is one method a run, set in `climate_variables.yaml`'s `et0` block and used by everything that reads it: dry months, the crop water balances, the snow balance, and the reference balance's growing period and wetness indicator. Each source computes it once for each climate it serves and names it on the baseline or climate line whenever the crop reads it.

The default is FAO-56 Penman-Monteith (Allen et al. 1998, Eq. 6; net radiation Eqs. 37–40, soil heat flux Eq. 43), the method GAEZ v4 uses for reference evapotranspiration (FAO & IIASA 2021, Ch. 3 and Appendix 3-1). Each month's rate is computed for its 15th and multiplied by its days, with extraterrestrial radiation by Eqs. 21–25, as FAO-56's Annex 2 tables are. Where the sun does not rise (polar night) ET0 is 0, and it is never negative; a cell missing any input is missing. The code reproduces FAO-56's worked examples 2, 8, 10, 14, 15, 16 and 17 (unit tests).

Penman-Monteith needs solar radiation, wind and humidity, which WorldClim 2.1 publishes only as 1970–2000 normals: its historical monthly weather and its CMIP6 projections carry temperature and rainfall alone. So the normals are held for every period, each with that period's own temperatures. Relative humidity is held, as for cacao (above), so each period's vapour pressure follows its own saturation pressure; the long-wave term uses the period's own temperatures. A change in sunshine, wind or humidity, past or projected, is not seen, and every result that reads ET0 says so.

WorldClim does not publish its wind's measurement height. FAO-56 says that "anemometers are placed at a chosen standard height, i.e., 10 m in meteorology and 2 or 3 m in agrometeorology", and its 2 m/s fallback is "the average over 2000 weather stations around the globe"; WorldClim's land mean is 2.8 m/s, against 2.7 m/s for that fallback raised to 10 m by Eq. 47. So the wind is read as measured at 10 m and lowered to 2 m by Eq. 47: a stated setting (`wind_height_m`), with a caveat that it is inferred.

Hargreaves (Eq. 52), the method until December 2026, stays an option (`method: hargreaves`). It needs only temperature, so it follows each period's warming in full, but nothing else. FAO-56 notes that it tends to overpredict in humid conditions and underpredict in high wind, and asks that it be checked against Penman-Monteith in each new region. `scripts/check_et0.py` does so, on 1970–2000, the period WorldClim has every input for. The count of dry months is sensitive to ET0: in Ethiopia, changing ET0 by 15% changes the count in about a third of cells, by about half a month on average. Measured December 2026:

| Region | Median annual ET0, Hargreaves | Penman-Monteith (wind read as 2 m / 10 m) | Dry-month count differs in | Mean change, Hargreaves − PM |
|---|---|---|---|---|
| Ethiopia | 1813 mm | 1992 / 1852 mm (−9% / −2%) | 18% / 24% of cells | +0.12 / +0.28 months |
| Colombia | 1628 mm | 1206 / 1186 mm (+35% / +37%) | 15% / 17% | +0.11 / +0.16 |
| Central America | 1527 mm | 1490 / 1453 mm (+3% / +5%) | 19% / 19% | −0.06 / +0.02 |

Hargreaves runs well high in humid Colombia, as FAO-56 warns, yet the count moves in only a fifth of cells: a month far from the half-ET0 line stays where it is. The caveat printed with every Hargreaves run gives the 10 m figures, and `tests/integration/test_et0_check_real_data.py` reruns the check and fails if the caveat stops matching the data.

The CI fixtures (CRU TS 4.10 clips) carry CRU's own potential evapotranspiration, which CRU computes by Penman-Monteith from its temperature, vapour pressure and cloud cover with a 1961–90 wind field (Harris et al. 2020, *Scientific Data* 7:109), so the science tests run Penman-Monteith offline, on inputs of their own period.

*Before and after.* Every crop that reads ET0 was measured against GAEZ v5's climate-only layer (fc0; 1981–2000, low inputs, rain-fed) with each method. Sections above that predate the switch give figures measured with Hargreaves.

| Crop, region | Mean score, Hargreaves → PM | r with GAEZ v5 fc0 | Mean diff |
|---|---|---|---|
| Wheat, Ethiopia | 0.286 → 0.283 | 0.852 → 0.850 | +0.088 → +0.084 |
| Wheat, India (68–97°E, 6–37°N) | 0.302 → 0.318 (GAEZ v5 0.341) | 0.881 → 0.901 | −0.039 → −0.023 |
| Wheat, 18 places | | 0.783 → 0.769 | −0.070 → −0.051 |
| Maize, Ethiopia | 0.388 → 0.406 | 0.864 → 0.870 | +0.021 → +0.039 |
| Maize, Colombia | 0.533 → 0.410 | 0.624 → 0.775 | +0.269 → +0.146 |
| Maize, Central America | 0.617 → 0.605 | 0.614 → 0.608 | +0.007 → −0.004 |
| Coffee, Ethiopia | 0.101 → 0.117 | 0.587 → 0.638 | −0.010 → +0.007 |
| Coffee, Colombia | 0.421 → 0.419 | 0.448 → 0.430 | +0.341 → +0.339 |
| Coffee, Central America | 0.503 → 0.507 | 0.548 → 0.569 | +0.239 → +0.243 |
| Cacao, Colombia | 0.643 → 0.540 | 0.716 → 0.753 | +0.245 → +0.142 |

Penman-Monteith lowers ET0 most where it is humid and cloudy, which lengthens the equivalent growing period there, and with it the wetness indicator and the wet season's losses: maize in Colombia came closer to GAEZ v5, as did cacao (above). Weighted by where wheat is grown, India went from 0.46 to 0.55 (GAEZ v5: 0.65), the Punjab from 0.34 to 0.44 (0.54). Where it is dry and windy, Penman-Monteith raises ET0: Kansas wheat went from 0.76 to 0.69 (0.91). Coffee's anchors moved little and still alert: Sidama 0.55 to 0.61 (below 0.70), Huila 0.59 to 0.58 (below 0.60). On the CRU TS fixtures, lowland maize fell in the Congo basin from 0.68 to 0.49 (GAEZ v5: 0.61) and in the western Amazon from 0.67 to 0.47 (GAEZ v5: 0, by its undocumented rule).

On real data (1970–2000 normals, Penman-Monteith) the seasons come out as expected: the Afar lowlands are dry all year; Mekelle is moist only in July–August; Jimma from March to October; southern Tanzania in its own summer (kept as an integration test). At Nazreth (Adama), 4 moist months give a growing period of 125 days by FAO's counting rule (15 days for the first moist month, 30 for each after, 20 for soil moisture); FAO's own example there, from average rainfall over 11 years with a different PET, gives 155. Projections are computed per model and then averaged, so a projected count can be fractional; the 5-model mean projects slightly fewer dry months in Ethiopia (−0.22 by 2041–2060 under SSP2-4.5, −0.51 by 2081–2100 under SSP5-8.5; with Hargreaves, −0.26 and −0.63). Coffee is the first profile to score it (below); each other crop needs a cited threshold first. ERA5 (`--source era5`) carries no monthly calculators, so a profile that scores dry months must use a WorldClim or manifest baseline.

### Climate variables and growing seasons

Each crop profile chooses its own climate variables (see PLUGIN.md, "Crop Profile Specification"); sources compute them from monthly climate with the calculators above. Annual means suit crops grown year-round with little seasonality; seasonal crops need growing-season variables. Maize scored `warmest_quarter_temp_c` (bio 10) until December 2026 (FAO Ecocrop's shortest maize cycle is 65 days, which Recocrop treats as a 3-month season); it is now GAEZ's maize types, scored on the seasonal curve's temperature profile and heat units (above).

Each threshold cites its own source. Where GAEZ v4 models the crop (wheat, maize, cacao, coffee), its tables are the source; otherwise FAO Ecocrop is, unless a crop-specific source is better because Ecocrop is too coarse. Until it became GAEZ's arabica (above), coffee took its optimum bands from the coffee literature (18–21 °C; Alègre 1959, as cited in DaMatta et al. 2007): Ecocrop's 14–28 °C arabica optimum is so broad that warming barely registered (about 1% of Ethiopia's current coffee area lost by 2100 under SSP5-8.5, against 26% with the literature optimum). Thresholds are not tuned to make calibration anchors pass: that would make the anchors circular.

Tea follows the same pattern (optimum 18–25 °C from De Costa et al. 2007) and adds a heat limit: the literature's "above 30 °C reduces shoot growth" is an air temperature, so it is scored one-sided against `warmest_month_max_temp_c` (bio 5), with Carr's (1972) 35 °C ceiling as the viable limit. Coffee had no daytime heat limit on purpose: DaMatta & Ramalho (2006) argue that coffee tolerates more heat than the classic pot studies suggested, so a cited limit was not available. Warm nights were a different matter, scored with the coldest month below. GAEZ's arabica now limits the days whose mean is above 25 °C and allows none above 30 °C. The stress at coffee's Central American reference (the Dry Corridor) is mainly drought, which calls for a dry-season variable instead.

The next two paragraphs are the record of the profile GAEZ's arabica replaced. Coffee scored `dry_months` (added December 2026) with the classes of Sys et al. (1993), as tabled by Grüter et al. (2022, PLoS ONE), who define a dry month exactly as `climate_variables.yaml` does, P < ½ PET: S1 1–4 months, S2 0–1 and 4–5, S3 5–6, N above 6. The optimum is S1. The source gives classes, not a curve, so the score falls by a third per month outside the optimum: 0 and 5 months (S2) score 0.67, 6 (S3) 0.33, 7 (N) 0. The trapezoid's ends, −2 and 7, are that interpolation, not published values. A mapping that scored 0 dry months as unsuitable was rejected: it contradicts the source (S2) and dropped Colombia's Huila, a premium producing region with almost no dry months, from 0.70 to 0.09. Measured on 1981–2000, with the mapping used:

| Region | GAEZ r before → after | Anchor before → after |
|---|---|---|
| Ethiopia | 0.573 → 0.562 | Sidama (origin) 0.48 → 0.39 |
| Colombia | 0.136 → 0.199 | Huila (production) 0.70 → 0.59 |
| Central America | −0.197 → −0.124 | Pacific coast (stress) 0.79 → 0.47 |

The stress reference now scores lower, as it should. Sidama falls because its coffee-climate cells (18–23 °C, at least 1000 mm) have a median of 4 dry months by our count and a tenth have 6 or more; Grüter used a different PET dataset. The ET0 method is not the main cause: with Penman-Monteith (1970–2000) the Sidama box scored 0.36–0.37 rather than 0.30, and with Penman-Monteith as the default (above), Sidama's anchor, redrawn since, went from 0.55 to 0.61 (`python -m scripts.check_et0 ethiopia --crop coffee` compares the two).

Coffee scored `coldest_month_min_temp_c` (bio 6, added December 2026) from the same table, "mean minimum temperature of coldest month": S1 10–19 °C, S2 7–10 and 19–21, S3 4–7 and 21–23, N below 4 and above 23. Grüter et al. score it on bio 6 too. Here the classes are of equal width on each side, so the trapezoid runs from 0 at the N boundaries to 1 at S1, and class boundaries score 1, 0.5 and 0. The cold side is frost. The science tests on CRU TS found it missing: coffee scored Bordeaux 0.35 and the Argentine Pampas 0.55 on WorldClim. The warm side is arabica's need for cool nights. Measured on 1981–2000:

| Region | GAEZ r before → after | Mean diff before → after | Anchor before → after |
|---|---|---|---|
| Ethiopia | 0.562 → 0.569 | +0.091 → +0.083 | Sidama (origin) 0.39 → 0.32 |
| Colombia | 0.199 → 0.013 | +0.260 → +0.196 | Huila (production) 0.59 → 0.59 |
| Central America | −0.124 → −0.140 | +0.417 → +0.357 | Pacific coast (stress) 0.47 → 0.47 |

Places checked by hand: Bordeaux 0.35 → 0.00, the Pampas 0.55 → 0.01, the Amazon lowland 0.56 → 0.32, Brazil's Sul de Minas 0.95 → 0.60 (a region with a history of coffee frosts), Yunnan's Pu'er 0.67 → 0.43. Sidama falls because 119 of its 432 cells have coldest-month nights below 10 °C, which the table rates S2. Colombia's correlation falls because GAEZ's coffee layer is the better of arabica and robusta: it rates Colombian cells whose coldest-month nights stay above 21 °C higher than the cooler ones (0.29 against 0.19), where arabica's table rates them lower. The two now agree on the warm cells (both 0.29); the difference left is the cooler cells, which Groundshift rates 0.50 and GAEZ 0.19.

Plugins that assume a profile shape must check it in `validate_config` and opt out when it is absent, rather than fall back to defaults. The retired phenology plugin once scored profiles without an annual temperature range against 0–50 °C defaults, which silently reported no stress.

### Provenance

Every output that reports a result names the data and models that produced it: the CLI prints a `baseline:` line (the source's `provenance()`, e.g. "WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); …") and, for projections, a `climate:` line, `export_emerging.py` writes a `climate` block, and the API returns `climate_dataset` and `climate_models` on each zone. GIS files (`--out`) carry the same lines in every layer's metadata (`data_1`, `caveat_1`, …, `plugins`), beside a `run.json` that lists every layer and a `report.txt` that is the report as printed, so a layer opened in QGIS or ArcGIS Pro, or copied elsewhere, still names its data. Choice is offered freely, but never hidden: a projection from a hand-picked model cannot pass as "what Groundshift says". Thresholds belong in crop profile files, which cite their sources, not in ad-hoc command-line overrides that leave no record.

**Only what was scored.** Results print `provenance_for(variables)`: the source's data plus the definitions of the variables this crop scores (and altitude only when scored), not every definition the run knows. A source without per-variable definitions gives its full `provenance()`.

Periods come from the data, never from assumptions: ERA5's averaging period is chosen at download, so `download_era5.py` records it in the files and `ERA5Source` reads it back (or says "period not recorded").

**Units.** The engine works on any numbers, whatever their source, provided their units are unambiguous. Threshold variable names end in their unit (`_c` degrees Celsius, `_mm`, `_m`, `_months`, `_index` for a ratio from 0 to 1, and `_fraction` for a share from 0 to 1, such as relative humidity), and the profile loader refuses any other name, any temperature above 60 (almost certainly Fahrenheit), negative rainfall and an index or fraction outside 0–1. The temperature check is a backstop only: a cold crop's limits written in Fahrenheit below 60 cannot be told apart from Celsius, so the name's unit is what counts.

**Defaults.** Users can choose models, sources and profiles; defaults follow a stated rule rather than "newest" or "most alarming": standard, openly published sources used by bodies such as FAO (GAEZ v4's crop tables where it models the crop, Ecocrop otherwise, WorldClim, the GAEZ v5 climate models), overridden only by a quotable crop-specific source. A source's age is recorded in its citation, not used as a verdict.

---

## Imagery Pipeline

`ImagerySource` is an ABC that mirrors `ClimateDataSource` exactly — same `fetch(variable, region, time_range) → DataArray` contract. This symmetry is intentional: imagery and climate data are both spatial evidence streams, and both deserve an interchangeable-source abstraction.

```python
class ImagerySource(ABC):
    @abstractmethod
    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        """Return a DataArray of imagery values for the named variable over the region."""
```

Implementations:

| Implementation | Data | Variable | Status |
|---|---|---|---|
| `Sentinel2Source` | Pre-computed NDVI composite GeoTIFF | `"ndvi"` | ✓ Complete |
| `LandsatSource` | Pre-computed OLS trend slope GeoTIFF (1985 to the download's end year, 2023 by default) | `"ndvi_trend"` | ✓ Complete |

### Divergence

NDVI is not a suitability modifier — it is an independent ground-truth signal that answers a different question: *is vegetation actually growing here?* It does not feed into the suitability score. Instead, it is compared against the climate score to produce a **divergence surface**.

```python
def compute_divergence(suitability: SuitabilityResult, ndvi: xr.DataArray) -> DivergenceResult:
```

NDVI ∈ [−1, 1] is normalized to [0, 1] via `(ndvi + 1) / 2` before subtraction, making it directly comparable to the suitability score.

| Divergence sign | Meaning |
|---|---|
| Positive | Climate model predicts viability, satellite sees weak vegetation — potential emerging stress or model overestimation |
| Zero | Model and observed signal agree |
| Negative | Satellite sees strong vegetation the model underestimates — possible microclimate, variety adaptation, or model gap |

The divergence surface is the most scientifically valuable output of the Describe phase. It is where farmer ground truth meets modelled climate — and where the two disagreeing is often more informative than either alone.

### DescribeResult

`DescribePhaseRunner` returns `DescribeResult`, not `SuitabilityResult`. This separates phase-specific output (which may include imagery signals) from the general suitability model (which Predict and Prescribe phases also use).

```python
@dataclass
class DescribeResult:
    suitability: SuitabilityResult
    divergence: DivergenceResult | None = None                    # Sentinel-2 (imagery_source)
    trend: TrendResult | None = None                              # Landsat (landsat_source)
    gaez_comparison: GaezComparisonResult | None = None           # GAEZ v5 suitability index (--gaez)
    gaez_climate_comparison: GaezComparisonResult | None = None   # GAEZ v5 climate-only fc0 (--gaez)
```

The runner takes `imagery_source` (Sentinel-2) and `landsat_source`, each optional: `divergence` is None without the first, and `trend` without the second. Without either, the output is a pure climate-envelope run.

---

## Reference Benchmark: FAO GAEZ v5

FAO's Global Agro-Ecological Zones model (GAEZ v5, FAO & IIASA, CC BY 4.0) is the most widely used independent estimate of crop suitability. Groundshift uses it the way it uses NDVI: as **evidence to compare against, never as an input to the score**. Where the two agree, that supports the model; where they disagree, either Groundshift has found something GAEZ misses or there is a bug worth finding.

```python
class GaezSource:  # groundshift/core/reference/gaez_source.py
    def __init__(self, base_dir, *, mapset=SUITABILITY, period="HP8100",
                 climate="AGERA5", scenario="HIST", management="LRLM"): ...  # or mapset=CLIMATE_ONLY
    def filename(self, crop_code: str) -> str: ...
    def fetch(self, crop_code: str, region: BoundingBox) -> xr.DataArray: ...  # 0–1, NaN for nodata

def compare_with_gaez(suitability: SuitabilityResult, gaez: xr.DataArray) -> GaezComparisonResult:
```

**Data choices.** Two 5 arc-minute layers, both for the 1981–2000 AgERA5 baseline, low input, rain-fed (`LRLM`): the closest GAEZ setting to smallholder farming. The suitability index (mapset `RES05-SXX`, "average suitability index of total grid cell"; FAO & IIASA 2021, Model Documentation, Table 7-4) is GAEZ's final answer: climate, then soil and terrain, over all land in the cell. The agro-climatic constraint factor (mapset `RES02-FC0`, fc0, "combined temperature, soil moisture and agro-climatic constraint factor"; Table 4-2) is GAEZ's climate alone, the question Groundshift answers. Comparing with both separates the two: at Karacadağ's uplands GAEZ v5 gives wheat 0.78 on climate and 0.26 after soil and terrain. Each constructor setting is one of GAEZ's own file-name dimensions, so a future projection is a settings change, not new code. Note that GAEZ v5 publishes low-input layers for the historical baseline only; its projections (2021–2100; SSP1-2.6, SSP3-7.0, SSP5-8.5) are high input only, and only SSP5-8.5 overlaps Groundshift's scenarios. Each crop profile names its GAEZ crop code for the suitability index in `gaez_crop_code` (3 letters, e.g. `WHE`) and for the climate-only layer in `gaez_climate_code` (4 letters, e.g. `WHEA`; GAEZ v4 Table 4-3); profiles without them (wine grape) are skipped.

**Alignment.** GAEZ's 5 arc-minute cells are averaged into each Groundshift cell (exactly 2 × 2 on the 10 arc-minute WorldClim grid). Averaging rather than interpolating keeps every value a real GAEZ value. NaN GAEZ cells are left out of a cell's average.

**Statistics.** `DescribeResult` carries one `GaezComparisonResult` per layer (`gaez_comparison`, `gaez_climate_comparison`). Each holds the signed surface (Groundshift − GAEZ) and, over cells where both have a value, the Pearson r, mean difference, and mean absolute difference. The indices measure different things (climate-envelope fit vs. share of attainable yield), so r — whether they rank places the same way — is the main agreement measure.

**Known differences to keep in mind.** By default both describe 1981–2000, but from different data (WorldClim's CRU-based monthly weather vs. GAEZ's AgERA5); with another `--baseline`, part of any difference is climate change between the periods. GAEZ's coffee suitability index is "best type" (the better of arabica and robusta per cell); Groundshift's coffee profiles are arabica, so the climate-only comparison uses GAEZ's arabica (`COFA`). In Central America the two gave r = −0.14 and 0.55 with Hargreaves ET0 (the climate-only r is 0.57 with Penman-Monteith; see **ET0**). AgERA5 can be warmer too: around Krasnoyarsk it runs 0.35 °C above WorldClim, and on WorldClim spring wheat's temperature factor there is 0.71, held down by its need for days at 15–30 °C (two-thirds of the cycle for the optimum), where GAEZ v5's is 0.99. The colder AgERA5 also changes which wheat GAEZ grows: in the Karacadağ lowland it is 0.7 °C colder than WorldClim, so GAEZ v5 finds days below 5 °C there and grows winter wheat, where Groundshift, with none, grows sub-tropical wheat. GAEZ v5 also gives a crop type nothing where it finds no calendar: its fc1, fc2, fc3 and fc0 layers are then 0 together. In dry places that is drought. In the per-humid lowlands it happens where GAEZ's documented tables do not lead there: in the western Amazon GAEZ v5 rates maize 0 and its temperature factor (fc1) is 0 too, while Appendix 5-1 leaves lowland maize at least 0.175 even in the "365+" class and Table A4-3.3's profile allows those temperatures. Measured with Hargreaves ET0, such cells were 48% of Colombia's comparison and added +0.20 to maize's +0.27 mean difference; they hold 28% of Colombia's maize area (Monfreda et al. 2008), where Groundshift scored 0.27. Where GAEZ v5 grows maize in every part of the cell, the mean difference was +0.08. With Penman-Monteith, maize's whole mean difference in Colombia is +0.146.

**Invariant if GAEZ ever feeds the score.** The design keeps a GAEZ scoring plugin cheap to add: a thin `GroundshiftPlugin` whose `fetch_data` wraps `GaezSource.fetch`. If that is ever built, the score passed to `compare_with_gaez` must be computed *without* that plugin, or the comparison partly measures GAEZ against itself. The guard belongs in the same change that adds the plugin.

---

## Plugin Architecture

See [PLUGIN.md](PLUGIN.md) for the full plugin development guide.

### The plugin contract, enforced

An audit in December 2026 found that no plugin had been run on real data, and that the engine did not keep the contract plugins declared: every registered plugin ran in describe and in predict, whatever `phase_applicability` said; the CMIP6-backed plugins fell back to SSP2-4.5 and 2040 when a run named no scenario; outputs never said which plugins had changed a score; and the limits the plugins used were uncited. Now:

- **Phases.** `Scorer.run(..., phase=)` takes `describe` or `predict` and runs only the plugins that name that phase. `PluginMetadata` refuses an empty or unknown phase, and refuses prescribe: plugins change scores, and what prescribe shows beside its recommendations is context (`core/context`), cited and never multiplied into a score.
- **The run's own period.** A plugin receives the run's `TimeRange`; in predict it carries the projection's scenario and horizon, and a plugin uses those or raises. No plugin has a default scenario or year.
- **Named data.** `LayerData.provenance` is required. The scorer puts one line per plugin that ran into `SuitabilityResult.plugins`, and the CLI prints them as `plugins:` with every describe and predict result (`plugins: none` when none ran).
- **Cited limits.** Plugin thresholds need sources, like envelope thresholds.

### Retired plugins

Six plugins were retired in that audit: frost risk, drought stress, heat stress, phenology, coffee leaf rust and groundwater. Drought re-scored annual rainfall with the envelope's own limits, and phenology rescaled the envelope's annual temperature; frost and heat used monthly and annual means for harm done on single nights and days; the leaf rust index was uncited and, as a ceiling, gave arabica's best climate (20 °C, 2000 mm) a score of 0; groundwater applied a 2018–2023 observation to rain-fed crops and future periods. Their code, data scripts, tests and profile keys are gone. [PLUGIN.md](PLUGIN.md#retired-plugins) gives each one's formula, the reason, and what a sound version needs; frost and heat need daily weather.

### Remaining plugins

None. The cooperative access plugin was retired too: its OpenStreetMap query mostly matched tags with no mapped points (amenity=coffee_mill: none worldwide), and what it did match was city roasters and cooperative offices of any kind. Land tenure became prescribe context (above).

### Auto-Registration

Plugins are meant to register themselves when their data is present: `build_plugin_registry(plugin_data_dir)` in `auto_registry.py` is where each plugin's file pattern goes. No plugin ships today, so it returns an empty registry. Once a plugin is added there, it registers only the plugins whose data files are present:

```python
from groundshift.plugins.auto_registry import build_plugin_registry

registry = build_plugin_registry(Path("data/plugin_data"))
# → empty today; a new plugin adds its file pattern here
```

The CLI's phase runners call `build_plugin_registry(_PLUGIN_DATA_DIR)`, so a plugin needs no configuration change once its data files are in `data/plugin_data/`. The API runs no pipeline; its plugins endpoint lists the plugins in `_KNOWN_PLUGINS` (`api/routes/plugins.py`), which a new plugin joins too.

### Plugin Interface Contract

```python
from abc import ABC, abstractmethod
import xarray as xr
from groundshift.models import (
    BoundingBox, TimeRange, LayerData, SuitabilityModifier, PluginMetadata
)

class GroundshiftPlugin(ABC):

    @property
    @abstractmethod
    def metadata(self) -> PluginMetadata:
        """Identity, threat tier, crop compatibility, data requirements."""

    @abstractmethod
    def validate_config(self, crop_profile: dict) -> bool:
        """Return True if this plugin can run for this crop profile."""

    @abstractmethod
    def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
        """Fetch the evidence for the run's own period and scenario (time_range),
        or raise; LayerData.provenance names the data."""

    @abstractmethod
    def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
        """
        Return a SuitabilityModifier with spatial DataArray fields.

        factor_value: DataArray, values in [0.0, 1.0]
            0.0 = stressor eliminates viability entirely
            1.0 = stressor has no effect
        probability: DataArray, values in [0.0, 1.0]
            Likelihood the stressor occurs at each cell.
        confidence: DataArray, values in [0.0, 1.0]
            Certainty of the factor and probability estimates.
        """

    @abstractmethod
    def describe(self, score: SuitabilityModifier) -> str:
        """Human-readable explanation of this modifier for reporting."""
```

Plugins that work with vector data (GeoDataFrames, polygon features) should use the adapter utility before returning:

```python
from groundshift.core.utils.raster import geodataframe_to_modifier
```

### SuitabilityModifier Contract

```python
@dataclass
class SuitabilityModifier:
    plugin_id:    str
    region:       BoundingBox
    factor_value: xr.DataArray   # [0.0, 1.0] — severity if stressor occurs (0 = catastrophic)
    probability:  xr.DataArray   # [0.0, 1.0] — likelihood stressor occurs
    confidence:   xr.DataArray   # [0.0, 1.0] — certainty of the estimates
    metadata:     dict           # must include "threat_tier"; "custom_weight" for custom tier
```

`threat_tier` and `custom_weight` are declared on `PluginMetadata` and copied into `metadata` by the plugin. The aggregator reads them there to route each modifier into the correct tier.

### Modifier Aggregation

The aggregator applies the three-tier formula (see Suitability Model section). It accepts the envelope surface produced by `compute_envelope` and a list of plugin modifiers, returning a `SuitabilityResult` containing the final score surface and aggregate confidence surface — both as DataArrays.

```python
def aggregate_modifiers(
    envelope: xr.DataArray,
    modifiers: list[SuitabilityModifier],
) -> SuitabilityResult:
    """
    Returns SuitabilityResult(score, confidence) as DataArrays.
    Envelope is the hard ceiling — zero envelope cells are always zero output.
    Plugins are routed by threat_tier in their metadata dict.
    """
```

`Scorer.run()` accepts the same `envelope: xr.DataArray` and delegates directly to `aggregate_modifiers`. Plugins whose `validate_config` returns `False` are skipped entirely.

---

## Technology Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Spatial database (planned) | PostGIS | 20+ year production track record; native support for complex spatial queries required by large AOI processing |
| Climate projections | CMIP6 | IPCC-standard ensemble; SSP scenarios directly comparable to policy frameworks |
| Imagery: current | Sentinel-2 | 10m resolution, free, global, 5-day revisit — best available for crop health monitoring |
| Imagery: historical | Landsat | 40+ year archive, free — no alternative for long-term trend analysis |
| Raster storage (planned) | COG on S3 | Cloud-native, no egress cost via AWS Open Data, supports HTTP range requests for partial reads |
| Language | Python 3.12 | Dominant in geospatial and data science ecosystems; GeoPandas, Rasterio, Xarray all mature |
| API framework | FastAPI | Async-native, automatic OpenAPI docs, Pydantic validation; clean boundary between pipeline and all client types |
| Offline formats (planned; writers exist) | MBTiles + KMZ | MBTiles is SQLite-backed, renders offline in CivTAK and standard map apps; KMZ is CivTAK native for polygon overlays |
| Infrastructure (planned) | AWS | Lambda for ingestion tasks, S3 for raster storage, RDS for PostGIS — scales with usage, manageable cost at research scale |
| Testing | pytest + TDD | All components tested before implementation; CI runs lint, the unit and science tests and pip-audit on every push and pull request to main |
| CI/CD | GitHub Actions | pytest, ruff, pip-audit vulnerability scanning |

---

## Coordinate Reference Systems

Grids, regions and anchor boxes are in **EPSG:4326 (WGS84 longitude/latitude)**, on WorldClim's 10′ grid. A layer that comes on another grid or CRS is averaged onto the score's cells: plugin layers by `on_grid` (`core/grid.py`), which takes a layer with no CRS as EPSG:4326, and an organisation's own data by `ManifestProvider`. The GIS writer stamps a CRS on any grid that has none, naming it explicitly. Metric work, and reprojection in a database, are planned.

---

## Performance Considerations

**Today.** Every source clips to the region as it reads, so a run holds only its region's cells: Ethiopia at 10′ is 72 × 90 cells. Projections read each model's files for the region, score them, then average. A monthly source caches the months it has read for a period, so the calculators share one read.

The GAEZ seasons' daily crop water balance is the slow part. It runs one day at a time over all of a season's calendars at once (`CropWater.run`). A profile's seasons, and the climate models of a projection, are scored side by side in threads (`compute_envelope`, `WorldClimFutureSource`). numpy releases the interpreter while it computes, so they share the cores. Each result is taken in the same order as one at a time would take it, so the scores are the same to the last bit. Checked on December 23, 2026: maize, wheat and cacao in Ethiopia, today's climate and a projection, were bitwise identical, and so were whole coffee and wheat Prescribe outputs.

At most `COMPUTE_AT_ONCE` season scores run together (`monthly_source.py`): the machine's cores, up to 8. Each holds its daily grids while it runs: 230 MB for a maize season on Ethiopia's box. That is down from 336 MB, since a season now lets go of the whole grid's weather once its own cells are copied, and the reference balance keeps only the last year's soil water while it settles. Measured on a maize projection there with 12 cores, before that trim: 8 at once took 196 s, 5 took 227 s and 3 took 256 s. All 20 at once (four seasons, five models) took 226 s and held 6.3 GB, so more only crowd each other. A machine with fewer cores runs fewer at once: slower, and with less memory.

On Ethiopia, with 12 cores (December 23, 2026), one projection (five models) takes 210 s for maize and 83 s for wheat, against 466–505 s and 152 s one at a time. The crops scored on their limits take seconds. A maize projection peaks at 1.9 GB of memory, against 490 MB one at a time. A maize Predict run (six projections) took 19 min 16 s. Prescribe scores the other crops on the loss zones' cells alone (`CellsOnlySource`), with the same scores there. A coffee run took 4 min 4 s (5 min 47 s one at a time); as GAEZ's arabica, whose loss zones are larger (263 to 1,174 cells), 5 min 58 s (December 24, 2026). A wheat run took 13 min 24 s (23 min 8 s): its own six projections, and loss zones of 653 to 1,897 cells, so scoring the others on them saves less.

**Planned.** Splitting large areas into tiles; caching clipped CMIP6 subsets; seasonal imagery composites updated as new scenes arrive; and API responses clipped to a box and simplified for mobile and web maps.

---

## Testing Strategy

```
tests/
  unit/               Logic tests on small arrays, files written to tmp folders
                      Envelope scoring, modifier aggregation, profile parsing,
                      API routes (on test folders), the CLI, GIS outputs,
                      and that every command the docs show parses
                      (test_doc_commands.py)
  unit/science/       The real engine on real climate, offline: CRU TS 4.10 clips
                      Crop regions score, places a crop cannot grow do not,
                      water regimes; a known gap would be a strict xfail (none open)
  unit/qgis_plugin_core/  The QGIS plugin's parts that need no QGIS
  integration/        Real-data checks against local WorldClim, CMIP6, GAEZ,
                      Monfreda and Prindex files (each skipped when its data is
                      absent; not run in CI)
  in_qgis/            The plugin inside QGIS, run with QGIS's own Python
  fixtures/cruts/     CRU TS 4.10 monthly normals (1981-2000) clipped around
                      anchors and check places; Open Database License (NOTICE.md)
  fixtures/etopo/     ETOPO1 altitude on the same 0.5° cells; free to
                      redistribute (NOTICE.md)
```

**Real climate in CI, without outside servers.** CI must not depend on data servers being up, and WorldClim's terms do not state that its files may be redistributed, so its real-data checks stay local. CRU TS (the observations WorldClim's historical weather is downscaled from) is published under the Open Database License, so `scripts/fixtures/build_cruts_fixture.py` clips it into `tests/fixtures/cruts/` (about 640 KB) and `tests/unit/science/` runs real profiles on it in every CI run. At CRU's 0.5° the checks are qualitative (above 0.5 where a crop grows, below 0.05 where it cannot); the fixture agrees with WorldClim within about 1 °C and 10% rainfall at every place. Seasons that place a cell in GAEZ's thermal climates need altitude too, so `scripts/fixtures/build_etopo_fixture.py` averages ETOPO1 (NOAA, Amante & Eakins 2009; "may be used and redistributed for free") onto the same cells into `tests/fixtures/etopo/` (about 200 KB), the land mean of its 1′ nodes in each cell, fetched from NOAA's ERDDAP server once at build time. Against WorldClim's elevation averaged into the same cells (682 cells, measured before the cacao places were added), the median difference is 0.9 m and 95% are within 12 m; the largest, 137 m, is a Himalayan foothill cell in the Punjab box. A known gap is pinned as a strict xfail, so fixing it turns CI red until the profile's `not_scored` declaration is updated; none is open today.

**Dependency advisories.** CI's security job installs every optional dependency group, so every package anyone installs is audited, and runs pip-audit on every push and pull request to main, and weekly, so a new advisory is found even when nothing is pushed. `scripts/check_audit.py` judges its report. Any advisory fails the build unless it is listed there with the reason it cannot reach Groundshift and the code that reason rules out. A listed one fails it again once it has a fixed release, once it is no longer reported, or once the shipped code (`groundshift/`, `scripts/`, `qgis_plugin/`) uses what it rules out, so an ignore lasts exactly as long as its reason. Tests keep the workflow honest: no workflow may pass pip-audit's own ignore flag, which would never expire, every audit must be judged by the script, and the audit must install every group in `pyproject.toml`. Listed now: CVE-2026-137940, Pillow's ImageMath crash, which no release fixes yet; Groundshift's only use of Pillow encodes its own arrays as PNG, and nothing uses `ImageMath`.

Every plugin must ship with the tests PLUGIN.md lists ([Testing Requirements](PLUGIN.md#testing-requirements)).

---

## Configuration

Groundshift reads no environment variables. A run is configured by:
- its command-line options (`groundshift run --help`; `groundshift list` gives the choices);
- the crop profile (`crop_profiles/<crop>.yaml`);
- the run settings in `climate_variables.yaml`: the ET0 method, the wind's measurement height, and the dry-month fraction.

Data folders are fixed under `data/`. Downloads that need an account use that service's own key file: ERA5 uses the CDS API's `~/.cdsapirc`. The API's host and port are uvicorn's options. Environment-based settings for a deployed service are planned with the run database.

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| Phase 1 — Describe | WorldClim baselines (published normals, any period 1960–2021, or your own data by manifest) + ERA5Source + Sentinel2Source + LandsatSource, DescribePhaseRunner, calibration anchors judged where the crop grows, NDVI divergence surface, Landsat trend surface, FAO GAEZ v5 comparison. CLI `groundshift run --phase describe --source --baseline --water --rainfall --inputs --imagery --gaez --out`. | ✓ Functional |
| Crop science | Water regimes (rain-fed, irrigated); GAEZ v4 crop types for wheat, maize, cacao and coffee (temperature profiles and heat units, winter crops, perennials); GAEZ v4 crop water balance (fc2) and agro-climatic constraints (fc3); held humidity; ET0 by FAO-56 Penman-Monteith (Hargreaves an option). Tea, olive and wine grape still score annual or bioclim variables. | ✓ Functional |
| Phase 2 — Predict | WorldClimFutureSource + PredictPhaseRunner + PredictResult, SSP2-4.5 and SSP5-8.5, periods 2021–2040 / 2041–2060 / 2081–2100, user-chosen models (`--gcm`, default 5-model mean), provenance on every output. Runs end to end on real data (since December 2026). Projections for tea, olive and wine grape stay provisional until those profiles move to growing-season variables; radiation, wind and humidity are held at their 1970–2000 normals. | ✓ Functional |
| Phase 3 — Prescribe | Delta surfaces, opportunity zone detection, loss zone detection, and alternative crops complete. `PrescribePhaseRunner` + `GainZoneDetector` + `LossZoneDetector` + `rank_alternatives`; CLI prints gaining/losing cells and opportunity and loss zone counts per scenario and period, then the other crops ranked by their projected suitability in the loss zones, each with its method. Land tenure context (Prindex, national, not scored) follows the alternatives; infrastructure context awaits a facility list whose coverage is known. Zone confidence is judged by a chosen trend rule, Mann-Kendall's test by default, until observations from the ground say which to trust (`scripts/check_trend_rules.py` measures each rule's chance rate and robustness). Known gaps: zones are "low" without `--imagery landsat`; scores from different methods are ranked together though not the same scale (the report says so). | Functional, with known gaps |
| GIS delivery | `--out` writes GeoTIFF, GeoPackage, `run.json` and `report.txt`; the QGIS plugin runs the engine and loads the layers styled, with a key. ArcGIS Pro toolbox planned. | ✓ QGIS; ArcGIS Pro planned |
| API + delivery | Endpoints live: crops, regions, emerging, runs, packages (MBTiles download), transitions, plugins. Offline writers `export_mbtiles.py` (zone mask tiles) and `export_kmz.py` (zone polygons) exist as library functions, not yet wired in. | API ✓; offline packages planned |
| Plugins | Contract enforced (phases, the run's own period, data named with every score). Frost, drought, heat, phenology, coffee leaf rust, groundwater and cooperative access retired December 2026; land tenure is prescribe context (Prindex). | Contract ✓; no score-changing plugin |
| Additional crops | Wine grape, olive, wheat, maize and cacao profiles shipped with calibration anchors and full structural validation. Seven crop profiles total. | ✓ Functional |
