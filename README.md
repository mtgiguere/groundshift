# Groundshift

**The ground is shifting under the world's smallholder farmers. Groundshift maps where — and what to do about it.**

Groundshift is an open geospatial intelligence platform that combines climate projections, satellite imagery, and agronomic science to track where crops are gaining and losing viability as the climate shifts. It is built for the NGOs, cooperatives, researchers, and extension services that work directly with the farmers most affected.

The platform is not just a loss map. Climate change is a redistribution story — some regions lose, others gain, and the transition zones in between are where the most urgent decisions are being made right now. Groundshift illuminates all three.

---

## The Problem

A smallholder coffee farmer in southern Ethiopia is making 20-year land investment decisions with no access to the same climate intelligence that institutional investors use. Her cooperative doesn't know that suitability in her valley has been quietly declining since 2015, or that a highland 200km north is emerging as a viable coffee zone with no experienced growers. That information asymmetry costs livelihoods.

Groundshift is built to close that gap.

---

## What Groundshift Does

For any supported crop and region, Groundshift produces a three-phase analysis:

**Describe** — Where are we now? Current crop suitability, checked against calibration anchors (places where the crop is known to grow well or to be under stress), FAO GAEZ v5 and, optionally, observed satellite signals. Where do models and ground truth agree? Where do they diverge, and what does that tell us?

**Predict** — Where are we heading? CMIP6 climate projections at two emission scenarios (SSP2-4.5 and SSP5-8.5) mapped against crop climate envelopes through 2100. Every output names its models and data and says what it cannot see.

**Prescribe** — What should happen next? Opportunity zones where suitability is emerging, loss zones where it is declining, the other crops ranked by how well they are projected to suit the land a crop is losing, and context that helps decide whether an opportunity is real or theoretical: land tenure today, infrastructure and market access planned.

---

## Anchor Crop: Coffee

Groundshift launches with Arabica coffee (*Coffea arabica*) as its anchor crop, for three reasons:

- It is the world's most traded smallholder commodity, supporting 125 million livelihoods
- Its climate envelope is narrow and well-documented, making it an ideal test case
- The stress signals are already measurable — this is not a future problem

Additional crop profiles (tea, cacao, maize, wine grape, olive, wheat) are included in the repository and follow the same pipeline.

---

## Key Capabilities

- **Crop climate envelope modeling** — thresholds on temperature, rainfall, dry months and other variables, with trapezoid scoring (viable min/max, optimal min/max); each threshold cites its source or says why it cannot
- **FAO's crop science for wheat, maize, cacao and coffee** — GAEZ v4's crop types (temperature profiles and heat units, winter crops, perennials), its crop water balance (fc2) and agro-climatic constraints (fc3, by input level with `--inputs`), relative humidity, and reference evapotranspiration by FAO-56 Penman-Monteith (Hargreaves an option); rain-fed and irrigated are separate runs (`--water`, `--rainfall`)
- **Choice of baseline period and data source** — "current" climate defaults to 1981–2000, FAO GAEZ v5's historical period; `--baseline` picks any period from 1960–2021 (e.g. 2001–2020, or 1970–2000 for WorldClim's published normals), or an organisation's own monthly climate described by a manifest (`--baseline path/to/manifest.yaml`). ERA5 reanalysis (period chosen at download, 2015–2024 by default) is available with `--source era5`. All implement the same `ClimateDataSource` interface. Every output names its baseline and period
- **Calibration anchor monitoring** — named reference zones (origin centers, production references, stress references) scored on every describe run, where the crop is grown (Monfreda harvested area); alerts fire when a documented high-suitability zone drops below its floor
- **Satellite imagery divergence** — Sentinel-2 NDVI composites compared against the climate suitability score; the signed divergence surface shows where model and ground truth agree or disagree; add `--imagery sentinel2`
- **FAO GAEZ v5 benchmark** — the climate suitability score compared, cell by cell, with two FAO layers (1981–2000 baseline, low input, rain-fed: the smallholder setting): GAEZ's crop suitability index, which adds soil and terrain to climate, and its climate-only agro-climatic constraint factor (fc0), which judges what Groundshift judges. A difference against the first but not the second is soil or terrain. Reports Pearson r, mean difference, and mean absolute difference for each. GAEZ v5 figures quoted elsewhere in this README are its suitability index unless they say otherwise. GAEZ is a reference only, never an input to the score; add `--gaez`
- **CMIP6 suitability projection** — WorldClim 2.1 CMIP6 downscaled projections (bias-corrected, same 10′ grid as the baseline), SSP2-4.5 and SSP5-8.5, periods 2021–2040 / 2041–2060 / 2081–2100; default is the mean of 5 models, or choose your own with `--gcm`; every output names the models used; run with `--phase predict`
- **Climate change delta surfaces** — signed per-cell suitability change (projected − current) per scenario and horizon; run with `--phase prescribe`
- **Opportunity zone detection** — cells below 0.3 now and gaining more than 0.1 (Groundshift's own cut-offs, printed with every run); appended to every Prescribe run
- **Landsat historical NDVI trend** — per-pixel OLS slope of annual NDVI from 1985 to the download's end year (2023 by default); add `--imagery landsat`
- **Loss zone detection** — cells at 0.3 or more now and losing more than 0.1 under projected scenarios; appended to every Prescribe run alongside opportunity zones
- **Confidence tiers** — zone confidence is `"low"` (projections only) or `"medium"` (the Landsat vegetation trend in the zone's own cells agrees, with `--imagery landsat`); Sentinel-2 is mapped but not counted, as it agreed with every gain whatever it saw
- **Trend rules, as options** — what "agrees" means is chosen with `--trend-rule`: the trend's sign, a size beyond what the sensor correction moves it by, a Mann-Kendall test corrected for autocorrelation (the default, at `--trend-alpha` 0.05), or both. No source sets one for this use, so `scripts/check_trend_rules.py` measures what each costs (how often it agrees on shuffled years, whether its answer holds under each sensor correction). The test is the default because it is the only rule whose chance rate held where it is set, about 2.5%, where the sign agreed about half the time. That is a Groundshift choice, and observations from the ground are to decide
- **Alternative crops** — every Prescribe run scores the other crops on the same projections, under the same water regime and input level, and ranks them by their mean projected suitability in the crop's loss zones, one column per scenario and period. Each crop is named with its method, as scores from different methods are not the same scale (see Known Limitations)
- **Field observations** — what people on the ground saw (crop declining or switched, vegetation greening or browning), one YAML file per organisation and region in `field_observations/`, for checking the trend rules and zones against. No farm or person can be found from a record: boxes of at least 0.1° a side, no field for a name. CC BY 4.0 by default, and files that may not be shared stay local. `python -m scripts.check_field_observations` checks them, and `python -m scripts.check_trend_rules --observations` reads each trend rule against them. Four records so far, from published repeat photography: the satellite disagrees with the photographs in three
- **Transition recommendations API** — `GET /api/v1/crops/{id}/transitions` has no region or climate to score crops on, so it ranks them by the Jaccard overlap of their profiles' `thresholds` instead; wheat, maize, cacao and coffee are compared there on annual rainfall alone
- **REST API** — FastAPI service; crops, regions, emerging, runs, packages, transitions and plugins endpoints all live; `GET /api/v1/packages/{crop_id}/{region_id}` streams an MBTiles file from `data/mbtiles/` for offline download
- **MBTiles and KMZ writers** (not wired in yet) — `scripts/export_mbtiles.py` writes a zone mask as a CivTAK-compatible MBTiles tile archive (zoom 4–10, TMS y-flip, one RGBA overlay colour) and `scripts/export_kmz.py` as KMZ (one polygon per zone cell); both are library functions that nothing calls yet. They read the engine's `y`/`x` grids as well as `lat`/`lon`
- **QGIS plugin** — runs Groundshift from inside QGIS and loads each run as a group of styled layers (suitability, change, opportunity and loss zones, anchors), each carrying its provenance in its metadata; crops and regions come from Groundshift itself (`groundshift list --json`). Groundshift runs as its own program, so nothing is installed into QGIS (docs/USAGE.md, "The QGIS plugin")
- **GIS files for QGIS and ArcGIS Pro** — `--out folder` writes a run's grids as GeoTIFF (suitability, change, opportunity and loss zones, imagery) and its calibration anchors as a GeoPackage, with `run.json` and the printed report; every layer carries the run's data, caveats and plugins in its metadata, so it still says what it rests on when opened elsewhere (docs/USAGE.md, "Using the results in QGIS or ArcGIS Pro")
- **Infrastructure and market-access context** (planned) — needs a facility list whose coverage is known (the cooperative access plugin's OpenStreetMap query was retired)
- **Plugin architecture** — evidence layers drop in without touching core logic and auto-register on data file presence; each runs only in the phases it names, uses the run's own period and scenario, can only lower a score, and is named with its data beside every score it changes. None ships today
- **Confidence surfaces** (planned) — a per-cell confidence beside each suitability output; the result model carries one, but it is not reported yet

---

## Who This Is For

Groundshift is designed to be useful to:

- **NGOs and development organizations** working on smallholder farmer resilience
- **Agricultural cooperatives** making regional investment and support decisions
- **Climate researchers** studying crop suitability shifts and human adaptation
- **Extension services** advising farmers on transition options
- **Journalists and policymakers** who need spatially honest communication of agricultural climate risk

It is not designed for institutional investors or land acquisition. The framing, outputs, and delivery mechanisms are oriented toward farmer welfare and information equity.

---

## Getting Started

### Prerequisites

- Python 3.12+
- WorldClim data on disk (see below); ERA5 is optional and carries annual means only, so today it serves olive alone
- For wheat, maize, cacao and coffee, GAEZ v4's agro-climatic constraint tables (`download_gaez_tables.py`, below)
- No database is needed

### Installation

```bash
git clone https://github.com/mtgiguere/groundshift.git
cd groundshift
pip install -e ".[dev]"
```

### Download climate and imagery data

```bash
# WorldClim v2.1 — 1970–2000 climate normals, monthly and bioclimatic, plus elevation,
# vapour pressure, solar radiation and wind (for Penman-Monteith evaporation and the
# relative humidity cacao and coffee are limited by) (~200 MB download, ~170 MB on disk)
python scripts/ingest/download_worldclim.py

# The default baseline, 1981–2000 (GAEZ v5's historical period), averaged from
# WorldClim's historical monthly weather (~1.2 GB download, ~75 MB kept).
# Any other period within 1960–2021 works the same way, e.g. --period 2001-2020.
python scripts/ingest/download_worldclim_historical.py --period 1981-2000

# ERA5 reanalysis — 2015–2024 recent observed climate (requires CDS API key)
# See https://cds.climate.copernicus.eu/how-to-api to set up ~/.cdsapirc
pip install -e ".[ingest]"   # installs cdsapi, pystac-client
python scripts/ingest/download_era5.py

# Sentinel-2 NDVI composite — free, no account required (uses AWS Earth Search)
# Ethiopia 2023: 15,077 scenes in 28 minutes, a 74 KB file (December 2026)
python scripts/ingest/download_sentinel2.py --region ethiopia --year 2023

# CMIP6 monthly projections, downscaled by WorldClim — free, no account required (~1.6 GB for the defaults)
python scripts/ingest/download_worldclim_future.py

# Landsat Collection 2 NDVI trend surface — free, no account required (uses Microsoft Planetary Computer)
# Computes the per-pixel OLS slope of annual NDVI from 1985 to --end-year (2023 by default),
# TM, ETM+ and OLI put on one scale fitted on the region (--harmonize region|roy2016|none);
# each year's NDVI is kept too, under every correction, for prescribe's --trend-rule
# Ethiopia 1985-2023: 67,922 scenes in about two hours, 131 MB kept in data/landsat/years (December 2026)
python scripts/ingest/download_landsat.py --region ethiopia

# FAO GAEZ v5 crop suitability and climate-only layers (~19MB for all crops) — free, no account required (FAO public bucket)
python scripts/ingest/download_gaez.py

# GAEZ v4 agro-climatic constraint tables (FAO & IIASA 2021, Appendix 5-1) — required for wheat, maize, cacao and coffee; CC BY-NC 4.0 (non-commercial), so downloaded, never shipped
python scripts/ingest/download_gaez_tables.py

# Where crops are grown (Monfreda et al. 2008), so calibration anchors are judged on the crop's own cells
# (~240MB download, ~60MB kept for the shipped crops); research, study or teaching use; never re-released
python scripts/ingest/download_monfreda.py

# Land tenure context for Prescribe (Prindex 2023-2024 survey, ~6MB) — free, CC BY-NC 4.0 (non-commercial)
python scripts/ingest/download_land_tenure.py
```

### Run your first analysis

```bash
# Describe current coffee suitability in Ethiopia (default baseline: 1981–2000)
groundshift run --crop coffee --region ethiopia --phase describe

# Output (real run, December 24, 2026; 11 seconds):
# Groundshift — Describe phase
#   crop:    coffee
#   region:  ethiopia
#   baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
#   arabica coffee: GAEZ v4 arabica coffee (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial scored over the year, on heat units above 0 °C (5500-8000 best) and on its days in each 5 °C class of the year, and on relative humidity: the annual mean and the lowest monthly mean, by GAEZ's Type A function; not in the subtropics, not in the temperate, not in the boreal, not in the arctic; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), (min(LGP, 270) - 60) / 180, at most 1; wetness and frost: GAEZ v4 agro-climatic constraints, Coffee arabica
#   water balance: GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.5) against the reference crop's need, Kc x ET0; its growing period, days above 5 °C with ETa at least 0.4 of ETm, sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, 1 = no loss to a short growing period
#   agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (GAEZ's LGP from the reference water balance, and its equivalent from annual rainfall over ET0), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
#   caveats:
#     - dry season: not scored (judged only through GAEZ v4's published rule, the growing period's harvest-index adjustment (Table 4-1), which marks down a dry season that is too long. Arabica's need for a short dry spell to flower is not scored: Sys, van Ranst, Debaveye & Beernaert (1993), as tabled in Grüter et al. (2022), PLoS ONE 17(1):e0261976, Table 1, rate 1-4 months with rainfall under half of PET best, 0 and 5 moderately suitable, 6 marginal and more not suitable. GAEZ has no such rule. Scored beside its growing period, the long side judged the same dryness twice: Ethiopia's mean score halved (0.16 to 0.09, December 2026).)
#     - arabica coffee: daily temperatures are interpolated from monthly means, as GAEZ reads its temperature profiles, so cold snaps and heat waves are not seen; relative humidity is the same for every period (its source is named with the climate data), so a change in humidity, past or projected, is not seen
#     - water balance: rain is the month's total spread evenly over its days, which lengthens the growing period where rain falls in storms; the soil holds a reference 100 mm, as GAEZ's reference balance does, whatever the real soil holds; GAEZ's matching leaf-area adjustment (Table 4-1) acts through its biomass model and is not applied
#     - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; the growing period is counted on rain spread evenly over each month, which lengthens it where rain falls in storms; yield lost to rainfall varying from year to year (GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#   cells:   6015 scored, 1710 viable (score > 0)
#   score:   min=0.000  mean=0.163  max=0.823
#
#   calibration anchors:
#     cells: where the crop is grown, from Monfreda et al. (2008) harvested area, circa 2000 (census 1997-2003), irrigated and rain-fed together; the whole box where its census cannot place the crop
#     [origin_center] Yirgacheffe / Sidama: 0.735  (expected >= 0.70)
#       cells at 991-2263 m only (43 cells); whole band: the crop map has only national statistics for coffee here, so it cannot place the crop within the band
#     [production_reference] Colombia Huila: n/a (outside region)  (expected >= 0.60)
#     [stress_reference] Central America Pacific Coast: n/a (outside region)  (stress reference — no floor)

# Choose the baseline period: 1970-2000 is WorldClim's published normals;
# other periods need download_worldclim_historical.py --period START-END first
groundshift run --crop coffee --region ethiopia --phase describe --baseline 2001-2020

# Add Sentinel-2 imagery divergence (reads data/sentinel2/sentinel2_ndvi_ethiopia.tif, from
# download_sentinel2.py --region ethiopia)
groundshift run --crop coffee --region ethiopia --phase describe --imagery sentinel2

# Additional output line (December 25, 2026):
#   divergence (climate - observed):  min=-0.888  mean=-0.468  max=0.386

# Add Landsat historical NDVI trend (reads data/landsat/landsat_ndvi_trend_ethiopia.tif, from
# download_landsat.py --region ethiopia)
groundshift run --crop coffee --region ethiopia --phase describe --imagery landsat

# Additional output line (December 25, 2026):
#   trend (NDVI/year):  mean=+0.0005  declining=1886  improving=4129 of the region's scored cells

# Compare with FAO GAEZ v5 (requires download_gaez.py; for a crop GAEZ v5 does not model, like wine grape,
# the run says "GAEZ v5 has no layer for this crop")
groundshift run --crop coffee --region ethiopia --phase describe --gaez

# Additional output lines (real run, default baseline, December 24, 2026):
#   GAEZ v5 (1981–2000, low input, rain-fed; diff = Groundshift - GAEZ):
#     suitability index, soil and terrain included:  r=0.577  mean diff=+0.145  mean |diff|=0.148  (6015 cells)
#     climate only, agro-climatic constraints (fc0):  r=0.826  mean diff=+0.052  mean |diff|=0.074  (6015 cells)

# Use ERA5 reanalysis instead of WorldClim baseline. ERA5 carries annual temperature,
# rainfall and altitude only, so it serves profiles that score just those (e.g. olive);
# every other crop needs a WorldClim baseline
groundshift run --crop olive --region ethiopia --phase describe --source era5

# Predict future suitability under both SSP scenarios for three 20-year periods
# (requires download_worldclim_future.py). Choose models with --gcm MODEL [MODEL ...]
groundshift run --crop coffee --region ethiopia --phase predict

# Output (real run, December 24, 2026; 53 seconds):
# Groundshift — Predict phase
#   crop:    coffee
#   region:  ethiopia
#   climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
#   arabica coffee: GAEZ v4 arabica coffee (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial scored over the year, on heat units above 0 °C (5500-8000 best) and on its days in each 5 °C class of the year, and on relative humidity: the annual mean and the lowest monthly mean, by GAEZ's Type A function; not in the subtropics, not in the temperate, not in the boreal, not in the arctic; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), (min(LGP, 270) - 60) / 180, at most 1; wetness and frost: GAEZ v4 agro-climatic constraints, Coffee arabica
#   water balance: GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.5) against the reference crop's need, Kc x ET0; its growing period, days above 5 °C with ETa at least 0.4 of ETm, sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, 1 = no loss to a short growing period
#   agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (GAEZ's LGP from the reference water balance, and its equivalent from annual rainfall over ET0), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
#   caveats:
#     - dry season: not scored (judged only through GAEZ v4's published rule, the growing period's harvest-index adjustment (Table 4-1), which marks down a dry season that is too long. Arabica's need for a short dry spell to flower is not scored: Sys, van Ranst, Debaveye & Beernaert (1993), as tabled in Grüter et al. (2022), PLoS ONE 17(1):e0261976, Table 1, rate 1-4 months with rainfall under half of PET best, 0 and 5 moderately suitable, 6 marginal and more not suitable. GAEZ has no such rule. Scored beside its growing period, the long side judged the same dryness twice: Ethiopia's mean score halved (0.16 to 0.09, December 2026).)
#     - arabica coffee: daily temperatures are interpolated from monthly means, as GAEZ reads its temperature profiles, so cold snaps and heat waves are not seen; relative humidity is the same for every period (its source is named with the climate data), so a change in humidity, past or projected, is not seen
#     - water balance: rain is the month's total spread evenly over its days, which lengthens the growing period where rain falls in storms; the soil holds a reference 100 mm, as GAEZ's reference balance does, whatever the real soil holds; GAEZ's matching leaf-area adjustment (Table 4-1) acts through its biomass model and is not applied
#     - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; the growing period is counted on rain spread evenly over each month, which lengthens it where rain falls in storms; yield lost to rainfall varying from year to year (GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#
#   [ssp245 / 2021-2040]  min=0.000  mean=0.151  max=0.815  viable=1613 cells
#   [ssp245 / 2041-2060]  min=0.000  mean=0.138  max=0.813  viable=1526 cells
#   [ssp245 / 2081-2100]  min=0.000  mean=0.113  max=0.808  viable=1353 cells
#   [ssp585 / 2021-2040]  min=0.000  mean=0.151  max=0.816  viable=1601 cells
#   [ssp585 / 2041-2060]  min=0.000  mean=0.127  max=0.810  viable=1445 cells
#   [ssp585 / 2081-2100]  min=0.000  mean=0.064  max=0.800  viable=872 cells
#
# Fewer cells stay viable: 1710 today (Describe above), 872 by 2081-2100 under
# SSP5-8.5. Prescribe shows where coffee loses and gains.

# Prescribe — change surfaces (projected minus current), opportunity and loss zones
# (requires WorldClim baseline and download_worldclim_future.py)
groundshift run --crop coffee --region ethiopia --phase prescribe

# Output (real run, December 24, 2026; about 6 minutes, most of it scoring the
# other crops, while "Scoring 6 other crops..." shows on stderr):
# Groundshift — Prescribe phase
#   crop:    coffee
#   region:  ethiopia
#   baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
#   arabica coffee: GAEZ v4 arabica coffee (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial scored over the year, on heat units above 0 °C (5500-8000 best) and on its days in each 5 °C class of the year, and on relative humidity: the annual mean and the lowest monthly mean, by GAEZ's Type A function; not in the subtropics, not in the temperate, not in the boreal, not in the arctic; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), (min(LGP, 270) - 60) / 180, at most 1; wetness and frost: GAEZ v4 agro-climatic constraints, Coffee arabica
#   water balance: GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.5) against the reference crop's need, Kc x ET0; its growing period, days above 5 °C with ETa at least 0.4 of ETm, sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, 1 = no loss to a short growing period
#   agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (GAEZ's LGP from the reference water balance, and its equivalent from annual rainfall over ET0), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
#   caveats:
#     - dry season: not scored (judged only through GAEZ v4's published rule, the growing period's harvest-index adjustment (Table 4-1), which marks down a dry season that is too long. Arabica's need for a short dry spell to flower is not scored: Sys, van Ranst, Debaveye & Beernaert (1993), as tabled in Grüter et al. (2022), PLoS ONE 17(1):e0261976, Table 1, rate 1-4 months with rainfall under half of PET best, 0 and 5 moderately suitable, 6 marginal and more not suitable. GAEZ has no such rule. Scored beside its growing period, the long side judged the same dryness twice: Ethiopia's mean score halved (0.16 to 0.09, December 2026).)
#     - arabica coffee: daily temperatures are interpolated from monthly means, as GAEZ reads its temperature profiles, so cold snaps and heat waves are not seen; relative humidity is the same for every period (its source is named with the climate data), so a change in humidity, past or projected, is not seen
#     - water balance: rain is the month's total spread evenly over its days, which lengthens the growing period where rain falls in storms; the soil holds a reference 100 mm, as GAEZ's reference balance does, whatever the real soil holds; GAEZ's matching leaf-area adjustment (Table 4-1) acts through its biomass model and is not applied
#     - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; the growing period is counted on rain spread evenly over each month, which lengthens it where rain falls in storms; yield lost to rainfall varying from year to year (GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#
#   [ssp245 / 2021-2040]  gaining= 413  losing=1365  mean_delta=-0.015
#   [ssp245 / 2041-2060]  gaining= 303  losing=1529  mean_delta=-0.028
#   [ssp245 / 2081-2100]  gaining= 224  losing=1626  mean_delta=-0.054
#   [ssp585 / 2021-2040]  gaining= 426  losing=1354  mean_delta=-0.016
#   [ssp585 / 2041-2060]  gaining= 293  losing=1558  mean_delta=-0.039
#   [ssp585 / 2081-2100]  gaining= 169  losing=1685  mean_delta=-0.103
#
#   opportunity zones (emerging — currently low suitability, meaningfully gaining):
#   [ssp245 / 2021-2040]    86 cells  confidence=low
#   [ssp245 / 2041-2060]   110 cells  confidence=low
#   [ssp245 / 2081-2100]   129 cells  confidence=low
#   [ssp585 / 2021-2040]    92 cells  confidence=low
#   [ssp585 / 2041-2060]   120 cells  confidence=low
#   [ssp585 / 2081-2100]   139 cells  confidence=low
#
#   loss zones (currently viable, meaningfully declining):
#   [ssp245 / 2021-2040]   262 cells  confidence=low
#   [ssp245 / 2041-2060]   455 cells  confidence=low
#   [ssp245 / 2081-2100]   763 cells  confidence=low
#   [ssp585 / 2021-2040]   265 cells  confidence=low
#   [ssp585 / 2041-2060]   584 cells  confidence=low
#   [ssp585 / 2081-2100]  1173 cells  confidence=low
#
#   alternatives where Coffee (Arabica) is losing (each crop's mean projected suitability over the zone's cells, 0-1):
#                                   ssp245     ssp245     ssp245     ssp585     ssp585     ssp585
#                                2021-2040  2041-2060  2081-2100  2021-2040  2041-2060  2081-2100
#     loss zone cells                  262        455        763        265        584       1173
#     Coffee (Arabica) itself         0.28       0.28       0.25       0.26       0.26       0.16  GAEZ v4 perennial
#     1. Maize                        0.75       0.77       0.77       0.77       0.78       0.76  GAEZ v4 crop cycles
#     2. Wheat                        0.56       0.52       0.46       0.53       0.49       0.31  GAEZ v4 crop cycles
#     3. Cacao                        0.26       0.32       0.34       0.29       0.33       0.32  GAEZ v4 perennial
#     4. Tea                          0.14       0.19       0.22       0.15       0.21       0.22  climate limits
#     5. Wine Grape                   0.17       0.10       0.07       0.15       0.08       0.01  climate limits
#     6. Olive                        0.15       0.08       0.03       0.15       0.06       0.00  climate limits
#     ranked by the average of the columns; — marks a projection with no loss zone, n/a a crop with no score in the zone
#     scored different ways (GAEZ v4 perennial, GAEZ v4 crop cycles, climate limits): all run 0-1 but are not the same scale, so compare crops scored the same way first
#
#   context (not scored):
#     land tenure: adults who think it likely they could lose the right to use their home or other property against their will in the next five years (Prindex round two (2023-2024), CC BY-NC 4.0; national, not farmland only)
#       Ethiopia: 21% (914 adults surveyed)
```

### Run tests

```bash
pytest                           # full suite (unit + integration)
pytest -m "not integration"      # what CI runs: no data files required
pytest -m integration            # real data on disk; each test skips when its data is absent
```

---

## Crop Profiles

Groundshift ships with the following crop profiles. Each profile defines the complete climate envelope and calibration anchors for the pipeline.

| Crop | Status | Calibration anchors |
|---|---|---|
| Arabica coffee | Active | Yirgacheffe/Sidama (origin), Colombia Huila (production), Central America Pacific (stress) |
| Tea | Active | Darjeeling (origin), Kenya Highlands Kericho (production), Assam Brahmaputra (stress) |
| Cacao | Active | Côte d'Ivoire Southwest (origin), Ghana Ashanti (production), Central Sulawesi (stress) |
| Maize | Active | Iowa Corn Belt (origin), Ethiopia Jimma/Wolega (production), NE Brazil Nordeste (stress) |
| Wine Grape | Active | Bordeaux (origin), Mendoza Argentina (production), Guadalquivir Lowlands Spain (stress) |
| Olive | Active | Levant / Galilee (origin), Sfax Tunisia (production), Jaén Province Spain (stress) |
| Wheat | Active | Karacadağ Anatolia (origin), Punjab Pakistan (production), Rajasthan India (stress) |

Adding a new crop requires only a YAML profile. See [PLUGIN.md](docs/PLUGIN.md) for the crop profile specification.

---

## Plugin System

Groundshift is designed for extensibility. Evidence layers beyond the core climate envelope are implemented as plugins that drop into the pipeline without modifying core logic.

No plugin changes a score today. The frost, drought, heat, phenology, coffee leaf rust and groundwater plugins were retired in December 2026: they scored the envelope's own variables a second time, used annual means for what happens on single nights and days, or rested on uncited limits. [PLUGIN.md](docs/PLUGIN.md#retired-plugins) says what a sound version of each needs; frost and heat need daily weather.

The cooperative access plugin was retired too: its OpenStreetMap query mostly matched tags with no mapped points. Land tenure is no longer a plugin. Prescribe shows it as context beside its recommendations, never multiplied into a score: for each country the region is named for, the share of adults who think it likely they could lose their home or land against their will, from Prindex's 2023–2024 survey (`python scripts/ingest/download_land_tenure.py`).

A plugin activates when its data files exist in `data/plugin_data/`, runs only in the phases it names, and is listed with its data (`plugins:`) beside every score it changes; runs without one say `plugins: none`.

See [PLUGIN.md](docs/PLUGIN.md) for complete plugin development documentation.

---

## Usage Guide

See [USAGE.md](docs/USAGE.md) for step-by-step instructions — both a plain-language section for cooperative and smallholder partners, and a technical section for field agronomists and NGO staff covering installation, data download, all three phases, the API, and offline package generation.

## Architecture

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system design, data flow, technology decisions, and pipeline structure.

---

## Development Philosophy

Groundshift is built under strict TDD discipline. Every pipeline component has tests before implementation. Every data transformation is validated at ingestion and output. Every output names its data and models and carries its caveats — the platform is honest about what it knows and what it is estimating.

AI-assisted development (Claude Code) is used throughout, operating under the same TDD discipline: no untested code merges regardless of how it was generated.

---

## Known Limitations

Groundshift's outputs are only as good as its crop profiles, and the current profiles have a known weakness. Read results with these in mind.

- **Some crops still score annual averages.** Tea and olive score annual mean temperature and annual rainfall (tea also the warmest month's maximum, olive altitude), and wine grape the growing-season temperature and annual rainfall. That works for crops grown year-round with little seasonality, and poorly for crops grown in one season of a strongly seasonal climate. Wheat, maize, cacao and coffee are scored GAEZ v4's way: each crop type on its temperature profile and heat units through its season (cacao's and coffee's over the year), its water by GAEZ's crop water balance (cacao's and coffee's by the growing period of the reference balance), and the yield lost to too much rain and to frost by GAEZ's agro-climatic constraints. How each profile got there, with the measurements at each step, is under [How the crop profiles were revised](#how-the-crop-profiles-were-revised).
- **Irrigated runs do not assess water supply.** `--water irrigated` scores heat and frost and drops rainfall; whether rivers, snowmelt or groundwater will keep supplying the water is a separate question (a groundwater check for irrigated runs is a plugin idea; the GRACE plugin was retired). Runs are rain-fed by default, and calibration anchors are judged only in runs of their own water regime: Punjab wheat (irrigated) scored 0.99 in an irrigated run (December 21, 2026, before Penman-Monteith) and is not judged in rain-fed ones. Mendoza's box reaches into the high Andes, so even irrigated it averaged 0.53 over the whole box; judged where grapes are grown it scores 0.79 (December 19, 2026).
- **Alternative crops are ranked across methods whose scores are not the same scale.** Prescribe ranks the other crops by their mean projected suitability where the crop is losing. Tea, olive and wine grape are scored on their cited climate limits, wheat and maize on GAEZ v4 crop cycles, and cacao and coffee as GAEZ v4 perennials. All run 0 to 1, but a 0.6 from one method is not the same suitability as a 0.6 from another, so the report names each crop's method; compare crops scored the same way first. Scoring maize's and wheat's daily water balance is most of a Prescribe run's time (about 6 minutes for coffee in Ethiopia, December 24, 2026, against 26.5 seconds before alternatives were scored), even with each crop scored on the loss zone's cells alone and the seasons and climate models run side by side. The API's `/transitions` has no climate to score crops on and still ranks them by the overlap of their limits.
- **Averaged rainfall misses drought timing.** Wheat and maize are judged by a crop water balance through their seasons, and cacao and coffee by the growing period of the reference balance; tea, wine grape and olive still score annual rainfall, and the same balance can serve them once their GAEZ parameters are written into their profiles. The balance spreads each month's rain evenly over its days, so it sees the season's water but not single dry spells or a failed year. Maize's semi-arid stress reference (Brazil's Nordeste) shows it: its real limit is erratic, short rains, yet it scored 0.94 where maize is grown (0.99 on annual rainfall; December 21, 2026, before Penman-Monteith), as its average rains suffice for a short cycle. GAEZ v5's climate-only layer gives the same box 0.90 against Groundshift's 0.89. GAEZ's rule for rain that varies from year to year (its constraint 'a') is for exactly this case, but GAEZ v4 does not apply it, and neither does Groundshift.
- **"Current" means 1981–2000 by default.** That is FAO GAEZ v5's historical period, chosen so results compare directly with GAEZ. The climate has moved since then, so some of the change Predict projects may already have happened. In Ethiopia, 2001–2020 is 0.5 °C warmer and 47 mm wetter than 1981–2000 on average. Under coffee's profile of the time, with its dry season scored, coffee suitability changed little on average (−0.002 above 2000 m), while 27% of the cells suitable in 1981–2000 scored lower (December 19, 2026, before Penman-Monteith). Every output prints its baseline so this is never hidden; `--baseline 2001-2020` (or any period up to 2021) gives the more recent picture.
- **No CO₂ effect.** The climate envelope scores temperature and rainfall only. Higher CO₂ (about 425 ppm in 2026) can change how crops respond to heat and drought; some experiments suggest it helps coffee tolerate heat. Groundshift does not model this.
- **Calibration anchors flag the problem.** When the profiles were first measured (December 18, 2026, on the 1970–2000 baseline), 13 of the 14 origin and production anchors raised an alert. Some pointed at the limitation above; others at anchor boxes that averaged in unsuitable terrain, or at irrigated reference regions a rain-fed envelope cannot score. Anchors are now judged where the crop is grown and only in runs of their own water regime, and the profiles have been revised (below); Jimma's maize, for one, now scores 0.97. Coffee's two alerted until coffee became GAEZ's arabica (below): Sidama now scores 0.74 against its 0.70 floor, and Huila, judged at the elevations where Colombia's coffee grows, 0.69 against 0.60.
- **Projections are provisional until a crop's profile is revised.** Revised so far (December 2026): coffee, tea, wine grape, maize, wheat and cacao (below). Olive's rainfall is cited but its temperature is not: for olive, treat Predict and Prescribe output as a test of the pipeline, not a finding. For tea and wine grape, which still score annual or growing-season averages, read projections with the first limitation in mind.

Every output names the climate data that produced it: the `baseline:` line (Describe, Prescribe) and the `climate:` line with its models (Predict, Prescribe). Quote results with those lines attached.

**How defaults are chosen.** Users can choose climate models, data sources and crop profiles. The defaults follow a stated rule rather than "newest" or "most alarming": standard, openly published sources used by bodies such as FAO (GAEZ v4's crop tables where GAEZ models the crop, FAO Ecocrop thresholds otherwise, WorldClim climate, the climate models FAO GAEZ v5 uses), overridden only by a crop-specific published source that can be quoted, with each threshold citing its own. A source's age is recorded, not used as a verdict: older and newer work can both be right or wrong.

---

## How the crop profiles were revised

Each step below was measured with the engine as it stood that day. The default baseline was 1970–2000 until December 18, 2026, and 1981–2000 since. ET0 was Hargreaves until Penman-Monteith became the default (the last step). [ARCHITECTURE.md](docs/ARCHITECTURE.md) gives each method, its deviations from FAO and how its gaps were measured.

- **Coffee and tea** (December 2026). Their optimums came from each crop's literature and their viable limits from FAO Ecocrop; tea also gained a cited heat limit on the warmest month's maximum temperature. Measured on the 1970–2000 baseline, today's Ethiopian coffee areas lost suitability while cooler highlands gained it, which matches the direction of published work (Moat et al. 2017, *Nature Plants*); the old profile showed almost no loss. For tea, the heat limit put 20–55% of East Africa's current tea area at risk by 2041–2100, depending on scenario; Ecocrop's thresholds alone showed none. Coffee later added dry months and the coldest month's nights, from the land-evaluation classes of Sys et al. (1993), as tabled by Grüter et al. (2022).
- **Maize, first** (1970–2000 baseline). It scored warmest-quarter temperature with FAO Ecocrop thresholds, and Iowa went from 0.00 to 1.00 (GAEZ v5: 0.82).
- **Wine grape and olive.** Wine grape scores Jones's growing-season temperature (April–October north, October–April south) and Ecocrop rainfall; Bordeaux went from 0.41 to 0.82 and Mosel from 0.00 to 0.75. Olive's rainfall was cited; its temperature stays declared uncited until a source is found.
- **Wheat, Ecocrop's season.** Wheat took FAO Ecocrop's planting-window method (Recocrop, Hijmans): the best 120-day season, every half-month within Ecocrop's wheat temperatures, plus Ecocrop annual rainfall. In Ethiopia it agreed with GAEZ v5 at r=0.570 (was 0.552), and at r=0.641 with GAEZ's climate-only layer; Beauce scored 0.73, the Pampas 0.85, Arsi in the Ethiopian highlands 0.76.
- **Winter wheat.** Winter wheat (sown in autumn, dormant through winter, needing cold to flower) was scored by GAEZ v4's test for winter crops: some days below 5 °C, at most 200, not colder than −8 to −11 °C, or colder under snow (down to −22 °C under deep snow; Fischer et al. 2002), enough cold to vernalize, then enough warmth after it. Each cell took the better of the two seasons, as GAEZ v4's wheat does. Kansas went from 0.20 to 0.81, Henan from 0.20 to 0.78, Anatolia (Karacadağ) from 0.18 to 0.52; places without winters, and Ethiopia, were unchanged. When snow cover was added, the Volga around Saratov went from 0.46 to 0.97 and the southern Urals around Orenburg from 0.00 to 0.98, with the belts above unchanged.
- **Sub-tropical wheat.** Lowland cells whose January stays above 5 °C get no winter wheat under GAEZ's rule, even where farmers sow in autumn: a quarter of the Karacadağ box (32 of 135 cells). GAEZ v4's wheat includes a sub-tropical type for places like these, sown as temperatures fall and grown through a mild winter, and Groundshift scored it with GAEZ v4's own numbers: no day below 5 °C, a calendar of 105 to 150 days started as temperatures fall, limits on its days in each 5 °C band, and not in the tropical lowland. Each cell took the best of the three seasons. Those 32 cells went from 0.16 to 0.39 (GAEZ v5: 0.31), the Punjab from 0.34 to 0.38, the Pampas from 0.85 to 0.86; the winter belts, Ethiopia (r=0.570) and places wheat cannot grow were unchanged. GAEZ v5 itself reaches those 32 cells mostly through winter wheat (median 1,859 kg/ha; its sub-tropical wheat, a median of 0): its AgERA5 climate is 0.7 °C colder there than WorldClim, enough for a median of about 48 days a year below 5 °C (GAEZ's LGPt5). The whole Karacadağ box went from 0.52 to 0.57, where GAEZ v5 gives 0.27. The difference was in its 103 upland cells, which the winter test passes almost everywhere and which scored 0.63 against GAEZ v5's 0.26 (0.74 with the crop water balance below). GAEZ's climate-only layer gives those upland cells 0.78, so the gap is GAEZ's soil and terrain, which Groundshift does not model, not climate.
- **Wheat's water balance.** Wheat's water was then judged by GAEZ v4's own crop water balance: day by day through each season, the rain and stored soil water against the crop's need (FAO-56), and the yield lost to the shortfall by stage (GAEZ's water-stress factor). It replaced the lower side of Ecocrop's annual rainfall, which cannot tell whether the rain falls while the crop grows. Across 16 wheat places, agreement with GAEZ v5's climate-only layer rose from r=0.43 to 0.82. The winter-rain lands gained most: NE Syria went from 0.13 to 0.61, Western Australia's wheatbelt from 0.37 to 0.97, Poltava from 0.49 to 0.69, the whole Karacadağ box from 0.57 to 0.72 (GAEZ's climate-only layer: 0.80; its lowland 0.67, its upland 0.74, against 0.89 and 0.78). Henan went the other way, from 0.78 to 0.43: most of its rain falls in the summer monsoon, after the wheat is harvested. In Ethiopia r with GAEZ v5 was 0.591 (climate-only: 0.668).
- **Maize, the FAO way.** Maize became GAEZ v4's own maize: three crop types (tropical lowland, tropical highland, temperate and subtropical), each on its temperature profile and heat units, judged on GAEZ's crop water balance. Too much rain is judged by GAEZ's agro-climatic constraints (the yield lost to pests, diseases and wet fields as the wet season lengthens) in place of Ecocrop's 1,800 mm ceiling. Agreement with GAEZ v5's climate-only layer rose in Ethiopia from r=0.76 to 0.86, in Colombia from 0.46 to 0.62 and in Central America from 0.45 to 0.61, where the ceiling had cut maize out of the humid lowlands (mean difference −0.45, then +0.01). Colombia ran high (+0.27), mostly where GAEZ v5 gives maize no calendar at all, by a rule its published tables do not give. The losses depend on how the crop is farmed: low inputs by default, as most smallholders farm, or `--inputs intermediate` or `high`.
- **Wheat, GAEZ's four types.** GAEZ's spring wheat replaced Ecocrop's planting window. GAEZ's tropical highland wheat, which GAEZ also grows in central India's tropical lowland where nights are cool enough, joined winter and sub-tropical wheat. Winter wheat is kept to the subtropics and temperate zone, no wheat grows on permafrost (GAEZ's frost index), and too much rain is judged by the agro-climatic constraints, as maize's is. Agreement with GAEZ v5 in Ethiopia rose to r=0.708 (climate-only: 0.852) and with its climate-only layer across India from 0.56 to 0.88. Weighted by where wheat is grown, India went from 0.31 to 0.46 (GAEZ v5: 0.65), Madhya Pradesh's Malwa plateau from 0.23 to 0.55 (0.62). The Ethiopian and Kenyan highlands ran above GAEZ v5 (Arsi 0.95 against 0.75), where our growing period is shorter than GAEZ's, so our wet-season losses are smaller. `--rainfall annual` gives the Ecocrop rainfall result.
- **Cacao, the first perennial.** Cacao became GAEZ v4's own cocoa, its common and hybrid types, scored over the year on heat units, on its days in each 5 °C band (none below 15 °C) and on relative humidity. GAEZ limits humidity for cocoa (annual mean 0.70–0.85 best, driest month 0.50–0.80); Groundshift reads it from WorldClim's vapour pressure, held at 1970–2000 for every period because neither WorldClim's historical weather nor its projections give it. A growing period under 270 days lowers the yield by GAEZ's rule for perennials (Table 4-1), and too much rain is judged by the agro-climatic constraints. Weighted by where cocoa is grown (with the Penman-Monteith evaporation below), Côte d'Ivoire and Ghana score 0.68 against GAEZ v5's climate-only 0.51 (the unrevised profile scored 0.17; agreement across cells r=0.67, was 0.44), Nigeria and Cameroon 0.89 (0.56), Bahia 0.75 (0.62); across six cocoa regions r is 0.51 to 0.81. Humidity keeps cocoa out of the northern savanna, where the Harmattan dries the air: northern Ghana scores 0.65 without it and 0 with it, as GAEZ v5 does. Groundshift runs above GAEZ v5 in every cocoa region. GAEZ v5 cuts cocoa further as the dry season lengthens, by a rule its documentation does not give and Groundshift does not copy; part of the rest is the wet season's losses, which ours rate lower.
- **Penman-Monteith.** Evaporation (reference ET0) became FAO-56 Penman-Monteith, the method GAEZ uses, in place of Hargreaves's estimate from temperature alone, which stays an option in `climate_variables.yaml`. WorldClim gives radiation, wind and humidity only as 1970–2000 normals, so they are held for every period, each with its own temperatures, and every result that reads ET0 says so. ET0 fell where it is humid and cloudy, and maize in Colombia came closer to GAEZ v5's climate-only layer (r=0.62 to 0.78, mean difference +0.27 to +0.15); it rose where it is dry and windy (Kansas wheat 0.76 to 0.69). Weighted by where wheat is grown, India went from 0.46 to 0.55 (GAEZ v5: 0.65); coffee's anchors still alert (Sidama 0.61, below 0.70).
- **Coffee, GAEZ's arabica.** Coffee became GAEZ v4's own arabica, a perennial scored over the year as cacao is: on heat units, on its days in each 5 °C band (none below 5 °C or above 30 °C, and limits on the cool days below 15 °C and the hot ones above 25 °C), on the driest month's relative humidity (0.40–0.80 best), and only in the tropics. Its water is judged by GAEZ's rule for perennials and too much rain by the agro-climatic constraints. It replaced the literature optimum, Ecocrop's limits and Sys's classes for the coldest month's nights and the dry months. Arabica's need for a short dry spell to flower is not in GAEZ, and the long side of Sys's dry-month classes would judge the same dryness twice alongside GAEZ's rule, so every coffee result names the dry season as not scored. Agreement with GAEZ v5's climate-only layer for arabica rose in Ethiopia from r=0.64 to 0.83, in Colombia from 0.43 to 0.71 and in Central America from 0.57 to 0.69; Colombia's old limits ran high (mean difference +0.34, now −0.01). Both anchors now pass. Sidama scores 0.74 (floor 0.70). Huila scores 0.69 (floor 0.60), judged at 800–2,000 m, where Colombia's coffee grows (García et al. 2014): the crop map spreads Huila's coffee over the valley floor and the páramo, where none grows. The projection changed most. Under the old limits, 1% of Ethiopia's coffee area that is suitable today became unsuitable by 2081–2100 under SSP5-8.5; under GAEZ's arabica, 46% does (26% under SSP2-4.5), from warming alone. Moat et al. (2017, *Nature Plants*) put 39–59% of Ethiopia's current growing area at risk (their abstract; the period and scenarios are in the paywalled text).

---

## Data Sources

| Data | Source | License | Status |
|---|---|---|---|
| Climate normals (1970–2000) and historical monthly weather (1960–2021) | WorldClim v2.1 (historical from CRU-TS 4.06) | CC BY 4.0 | ✓ Integrated |
| Recent observed climate (annual means; 2015–2024 by default) | ERA5 (Copernicus/ECMWF) | Copernicus licence | ✓ Integrated |
| Climate projections (Predict, Prescribe) | WorldClim 2.1 CMIP6 downscaled (Fick & Hijmans 2017; CMIP6 modelling groups) | CC BY 4.0 | ✓ Integrated |
| Perceived land tenure insecurity, national (Prescribe context) | Prindex round two, 2023–2024 | CC BY-NC 4.0 (non-commercial) | ✓ Integrated |
| Crop suitability and agro-climatic reference (benchmark only) | FAO GAEZ v5 (FAO & IIASA) | CC BY 4.0 | ✓ Integrated |
| Agro-climatic constraints: yield lost to wetness and frost, by crop type (wheat, maize, cacao, coffee) | FAO & IIASA 2021, GAEZ v4 Model Documentation, Appendix 5-1 | CC BY-NC 4.0 (non-commercial; downloaded, never shipped) | ✓ Integrated |
| Where crops are grown (calibration anchors) | Monfreda, Ramankutty & Foley 2008 (EarthStat), via UC Davis | Research, study or teaching; no re-release without permission | ✓ Integrated |
| Satellite imagery | Sentinel-2 L2A (ESA Copernicus, via AWS Earth Search) | Copernicus Sentinel data licence: free, full and open; files carry "Contains modified Copernicus Sentinel data [Year]" | ✓ Integrated |
| Historical NDVI trend | Landsat Collection 2 Level-2 (USGS, via Microsoft Planetary Computer) | No restrictions on use or redistribution (USGS); files state the source | ✓ Integrated |
| Soil properties | SoilGrids 250m (ISRIC) | CC BY 4.0 | Planned |
| Surface water | JRC Global Surface Water | CC BY 4.0 | Planned |
| Smallholder farm locations | SPAM 2020 (IFPRI) | CC BY 4.0 | Planned |

---

## License

MIT License, as declared in `pyproject.toml`.

Data sources carry their own licenses — see the table above for status and attribution requirements.

---

## Contributing

Groundshift welcomes contributions, especially crop profiles, regional data integrations, and plugin implementations. Please read [PLUGIN.md](docs/PLUGIN.md) before writing any plugin code, and ensure full test coverage accompanies any submission.

Open an issue before beginning significant work — coordination avoids duplication.

---

## Project Status

Active development. The Describe, Predict, and Prescribe phases are complete and runnable end-to-end. Describe covers climate envelope scoring, calibration anchor monitoring, Sentinel-2 NDVI divergence, and Landsat historical trend detection. Predict covers CMIP6 projections under SSP2-4.5 and SSP5-8.5 through 2100. Wheat, maize and cacao are scored the FAO way (GAEZ v4's crop types, crop water balance and agro-climatic constraints), with reference evapotranspiration by FAO-56 Penman-Monteith. Prescribe computes signed delta surfaces, detects opportunity and loss zones with confidence tiers (low, or medium where the Landsat trend in the zone's own cells agrees with the projections, given with `--imagery landsat`, by a trend rule the user chooses, Mann-Kendall's test by default), and ranks the other crops by their projected suitability in the loss zones. The REST API covers crops, regions, emerging zones, runs, packages (MBTiles download), transition recommendations, and plugin availability. Writers for two offline formats exist, `export_mbtiles.py` (zone tiles) and `export_kmz.py` (zone polygons), but nothing calls them yet. No plugin changes a score: six climate plugins and the cooperative access plugin were retired in December 2026 (docs/PLUGIN.md says why). Prescribe shows land tenure (Prindex) as cited context beside its recommendations. Any phase can write its results as GIS files (`--out`) for QGIS, ArcGIS Pro or any GIS, each layer carrying the run's provenance, and a QGIS plugin runs Groundshift and loads them as styled layers. Seven crop profiles active: coffee (arabica), tea, cacao, maize, wine grape, olive, wheat.

| Component | Status |
|---|---|
| Core models (BoundingBox, TimeRange, LayerData, PluginMetadata) | ✓ Complete |
| SuitabilityModifier (factor_value, probability, confidence as DataArrays) | ✓ Complete |
| SuitabilityResult (score, confidence as DataArrays) | ✓ Complete |
| DescribeResult (suitability, divergence, trend, GAEZ v5 comparisons) | ✓ Complete |
| DivergenceResult (climate vs. observed NDVI surface) | ✓ Complete |
| PredictProjection (scenario + horizon_year + suitability) | ✓ Complete |
| PredictResult (list of projections) | ✓ Complete |
| ChangeProjection (scenario + horizon_year + delta DataArray) | ✓ Complete |
| PrescribeResult (list of change projections) | ✓ Complete |
| TrendResult (per-pixel NDVI/year slope DataArray) | ✓ Complete |
| OpportunityZone (scenario + horizon_year + mask DataArray + confidence) | ✓ Complete |
| OpportunityZoneResult (list of opportunity zones) | ✓ Complete |
| Plugin base class (GroundshiftPlugin ABC) | ✓ Complete |
| Plugin registry | ✓ Complete |
| Three-tier aggregator (existential / stress / custom, envelope as hard gate) | ✓ Complete |
| Scorer (plugin orchestration + aggregation) | ✓ Complete |
| ClimateThreshold + EnvelopeScorer (trapezoid scoring, scalar + spatial DataArray) | ✓ Complete |
| Crop profile YAML loader | ✓ Complete |
| ClimateDataSource ABC | ✓ Complete |
| compute_envelope (envelope pipeline step) | ✓ Complete |
| WorldClim normals provider (1970–2000 published normals, `--baseline 1970-2000`) | ✓ Complete |
| ManifestProvider (an organisation's own monthly GeoTIFFs, `--baseline manifest.yaml`) | ✓ Complete |
| ET0: FAO-56 Penman-Monteith (default) and Hargreaves, set in `climate_variables.yaml` | ✓ Complete |
| GAEZ v4 crop types (annual, winter, perennial), crop water balance (fc2), agro-climatic constraints (fc3) | ✓ Complete (wheat, maize, cacao, coffee) |
| Water regimes (`--water` rain-fed or irrigated, `--rainfall` balance or annual, `--inputs`) | ✓ Complete |
| Anchors judged where the crop is grown (Monfreda et al. 2008) | ✓ Complete |
| FAO GAEZ v5 comparison (`--gaez`: suitability index and climate-only fc0) | ✓ Complete |
| MonthlyClimateSource + WorldClim historical provider (any period 1960–2021; default 1981–2000) | ✓ Complete |
| ERA5Source (annual means, 2015–2024 by default) | ✓ Complete |
| ImagerySource ABC | ✓ Complete |
| Sentinel2Source (NDVI from pre-computed GeoTIFF) | ✓ Complete |
| compute_divergence (climate score − normalized NDVI) | ✓ Complete |
| Calibration anchor model + loader + scorer | ✓ Complete |
| Regions resolver (Ethiopia, Colombia, Central America) | ✓ Complete |
| DescribePhaseRunner (climate + optional imagery, returns DescribeResult) | ✓ Complete |
| WorldClimFutureSource (WorldClim CMIP6 downscaled; user-chosen models, averaged) | ✓ Complete |
| PredictPhaseRunner (SSP2/SSP5 × 2021–40/2041–60/2081–2100, returns PredictResult) | ✓ Complete |
| PrescribePhaseRunner (delta surfaces from DescribeResult + PredictResult) | ✓ Complete |
| GainZoneDetector (below 0.3 now, gaining more than 0.1; confidence tiers) | ✓ Complete |
| LossZoneDetector (0.3 or more now, losing more than 0.1; confidence tiers) | ✓ Complete |
| Alternative crops (each crop's projected suitability in the loss zones; `core/opportunity/alternatives.py`) | ✓ Complete (scores from different methods are not the same scale; the report says so) |
| TransitionRecommender (Jaccard overlap of the profiles' `thresholds`; the API's `/transitions` only) | ✓ Complete |
| LandsatSource (file-backed ImagerySource, OLS trend slope GeoTIFF) | ✓ Complete |
| CLI (`groundshift run --crop --region --phase --source --baseline --gcm --water --rainfall --inputs --imagery --gaez --out`; `groundshift list`) | ✓ Complete |
| GIS files (`--out`: GeoTIFF grids and GeoPackage anchors carrying the run's provenance; opened in QGIS 3.20, not yet tested in ArcGIS Pro) | ✓ Complete |
| QGIS plugin (`qgis_plugin/`; tested on QGIS 3.20, Windows; `python -m scripts.build_qgis_plugin` builds the zip) | ✓ Complete (experimental) |
| ArcGIS Pro toolbox | Planned |
| Raster utility (geodataframe_to_modifier) | ✓ Complete |
| WorldClim download script | ✓ Complete |
| ERA5 download script | ✓ Complete |
| Sentinel-2 download script (AWS Earth Search, free, no auth; clouds masked per pixel) | ✓ Complete |
| WorldClim CMIP6 download script (UC Davis, https, free, no auth) | ✓ Complete |
| Landsat download script (Microsoft Planetary Computer, free, no auth; clouds masked per pixel; TM, ETM+ and OLI on one scale; OLS trend) | ✓ Complete |
| REST API — GET /api/v1/crops, GET /api/v1/crops/{id} | ✓ Complete |
| REST API — GET /api/v1/regions, GET /api/v1/regions/{id} | ✓ Complete |
| REST API — GET /api/v1/crops/{id}/emerging (pre-computed results, ?region= filter) | ✓ Complete |
| Emerging zone export script (`scripts/export_emerging.py --crop --region [--imagery] [--trend-rule] [--trend-alpha]`) | ✓ Complete |
| Zone trend rules (sign, size, significance, both) and their yardstick (`scripts/check_trend_rules.py`) | ✓ Complete (the test is the default until observations from the ground say otherwise) |
| REST API — GET /api/v1/runs (?crop_id= and ?region_id= filters) | ✓ Complete |
| MBTiles writer (`scripts/export_mbtiles.py` — CivTAK offline delivery, TMS y-flip; a library function) | Written, not wired in |
| REST API — GET /api/v1/packages, GET /api/v1/packages/{crop_id}/{region_id} (streams MBTiles) | ✓ Complete |
| REST API — GET /api/v1/crops/{id}/transitions (Jaccard overlap of the profiles' `thresholds`; no climate to score on) | ✓ Complete |
| KMZ writer (`scripts/export_kmz.py` — CivTAK polygon overlay, stdlib only; a library function) | Written, not wired in |
| Plugin contract enforced: phases, the run's own period and scenario, data named with every score (`plugins:`) | ✓ Complete |
| Frost, drought, heat, phenology, coffee leaf rust and groundwater plugins | Retired December 2026 (docs/PLUGIN.md) |
| Cooperative access plugin | Retired December 2026 (docs/PLUGIN.md) |
| Land tenure context in Prescribe (Prindex national shares; reproduces Prindex's published 23% and Madagascar 19%) | ✓ Complete |
| Field observation format and its check (`field_observations/`, `scripts/check_field_observations.py`); four records from published repeat photography, read against the trend rules (`check_trend_rules --observations`), not yet against the zones | ✓ Complete |
| Plugin auto-registry (`build_plugin_registry` — registers a plugin when its data is present; empty until one ships) | ✓ Complete |
| Mutation audit script (`scripts/mutation_audit.py` — operator-flip survivor reporting) | ✓ Complete |
| REST API — GET /api/v1/plugins (availability status for all known plugins) | ✓ Complete |

*Built with the belief that information equity is a precondition for climate adaptation justice.*
