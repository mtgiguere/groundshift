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

**Describe** — Where are we now? Current crop suitability mapped against observed satellite signals. Where do models and ground truth agree? Where do they diverge, and what does that tell us?

**Predict** — Where are we heading? CMIP6 climate projections at two emission scenarios (SSP2-4.5 and SSP5-8.5) mapped against crop climate envelopes through 2100. Confidence surfaces included — we are honest about uncertainty.

**Prescribe** — What should happen next? Opportunity zones where suitability is emerging, transition recommendations for stressed regions, and the infrastructure and market-access context that determines whether an opportunity is real or theoretical.

---

## Anchor Crop: Coffee

Groundshift launches with Arabica coffee (*Coffea arabica*) as its anchor crop, for three reasons:

- It is the world's most traded smallholder commodity, supporting 125 million livelihoods
- Its climate envelope is narrow and well-documented, making it an ideal test case
- The stress signals are already measurable — this is not a future problem

Additional crop profiles (tea, cacao, maize, wine grape, olive, wheat) are included in the repository and follow the same pipeline.

---

## Key Capabilities

- **Crop climate envelope modeling** — temperature, precipitation, altitude thresholds with trapezoid scoring (viable min/max, optimal min/max)
- **Choice of baseline period and data source** — "current" climate defaults to 1981–2000, FAO GAEZ v5's historical period; `--baseline` picks any period from 1960–2021 (e.g. 2001–2020, or 1970–2000 for WorldClim's published normals), or an organisation's own monthly climate described by a manifest (`--baseline path/to/manifest.yaml`). ERA5 reanalysis (period chosen at download, 2015–2024 by default) is available with `--source era5`. All implement the same `ClimateDataSource` interface. Every output names its baseline and period
- **Calibration anchor monitoring** — named reference zones (origin centers, production references, stress references) scored on every run; alerts fire when a documented high-suitability zone drops below threshold
- **Satellite imagery divergence** — Sentinel-2 NDVI composites compared against the climate suitability score; the signed divergence surface shows where model and ground truth agree or disagree; add `--imagery sentinel2`
- **FAO GAEZ v5 benchmark** — the climate suitability score compared, cell by cell, with two FAO layers (1981–2000 baseline, low input, rain-fed: the smallholder setting): GAEZ's crop suitability index, which adds soil and terrain to climate, and its climate-only agro-climatic constraint factor (fc0), which judges what Groundshift judges. A difference against the first but not the second is soil or terrain. Reports Pearson r, mean difference, and mean absolute difference for each. GAEZ v5 figures quoted elsewhere in this README are its suitability index unless they say otherwise. GAEZ is a reference only, never an input to the score; add `--gaez`
- **CMIP6 suitability projection** — WorldClim 2.1 CMIP6 downscaled projections (bias-corrected, same 10′ grid as the baseline), SSP2-4.5 and SSP5-8.5, periods 2021–2040 / 2041–2060 / 2081–2100; default is the mean of 5 models, or choose your own with `--gcm`; every output names the models used; run with `--phase predict`
- **Climate change delta surfaces** — signed per-cell suitability change (projected − current) per scenario and horizon; run with `--phase prescribe`
- **Opportunity zone detection** — cells currently low-suitability but meaningfully gaining; appended to every Prescribe run; confidence tier (low/medium/high) reflects how many independent signals agree
- **Landsat historical NDVI trend** — per-pixel OLS slope over the full Landsat archive (1985–present); add `--imagery landsat`
- **Loss zone detection** — cells currently viable but meaningfully declining under projected scenarios; appended to every Prescribe run alongside opportunity zones; same confidence tier logic
- **Dynamic confidence tiers** — zone confidence is `"low"` (CMIP6 only), `"medium"` (CMIP6 + Landsat or Sentinel-2 agrees), or `"high"` (all three agree); no hardcoded values
- **Transition recommendations** — for losing regions, ranks alternative crops by Jaccard overlap of viable climate envelopes; the higher the score, the more similar the climate requirements
- **Transition recommendations API** — `GET /api/v1/crops/{id}/transitions` ranks candidate crops by Jaccard envelope overlap; live alongside the CLI output
- **REST API** — FastAPI service; crops, regions, emerging, runs, packages, and transitions endpoints all live; `GET /api/v1/packages/{crop_id}/{region_id}` streams a pre-generated MBTiles file for offline download
- **MBTiles export** — `scripts/export_mbtiles.py` converts any zone mask to a CivTAK-compatible MBTiles tile archive (zoom 4–10, TMS y-flip, configurable RGBA overlay colour)
- **KMZ export** — `scripts/export_kmz.py` converts any zone mask to KMZ (ZIP-compressed KML); one Polygon placemark per zone cell, ABGR colour-coded; CivTAK native format for polygon overlays
- **QGIS plugin** — runs Groundshift from inside QGIS and loads each run as a group of styled layers (suitability, change, opportunity and loss zones, anchors), each carrying its provenance in its metadata; crops and regions come from Groundshift itself (`groundshift list --json`). Groundshift runs as its own program, so nothing is installed into QGIS (docs/USAGE.md, "The QGIS plugin")
- **GIS files for QGIS and ArcGIS Pro** — `--out folder` writes a run's grids as GeoTIFF (suitability, change, opportunity and loss zones, imagery) and its calibration anchors as a GeoPackage, with `run.json` and the printed report; every layer carries the run's data, caveats and plugins in its metadata, so it still says what it rests on when opened elsewhere (docs/USAGE.md, "Using the results in QGIS or ArcGIS Pro")
- **Opportunity zone identification with infrastructure context** — scoring against cooperative and market access layers (planned)
- **Plugin architecture** — evidence layers drop in without touching core logic and auto-register on data file presence; each runs only in the phases it names, uses the run's own period and scenario, and is named with its data beside every score it changes
- **Confidence visualization** — uncertainty surfaces alongside every suitability output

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
- WorldClim data on disk (see below) — ERA5 optional but recommended for current-period analysis
- PostgreSQL 15+ with PostGIS 3.4+ (for future phases — not required for Describe phase)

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
# relative humidity cacao is limited by) (~200 MB download, ~170 MB on disk)
python scripts/ingest/download_worldclim.py

# The default baseline, 1981–2000 (GAEZ v5's historical period), averaged from
# WorldClim's historical monthly weather (~1.2 GB download, ~75 MB kept).
# Any other period within 1960–2021 works the same way, e.g. --period 2001-2020.
python scripts/ingest/download_worldclim_historical.py --period 1981-2000

# ERA5 reanalysis — 2015–2024 recent observed climate (requires CDS API key)
# See https://cds.climate.copernicus.eu/how-to-api to set up ~/.cdsapirc
pip install -e ".[ingest]"   # installs cdsapi, pystac-client, stackstac
python scripts/ingest/download_era5.py

# Sentinel-2 NDVI composite — free, no account required (uses AWS Earth Search)
python scripts/ingest/download_sentinel2.py --region ethiopia --year 2023

# CMIP6 monthly projections, downscaled by WorldClim — free, no account required (~1.6 GB for the defaults)
python scripts/ingest/download_worldclim_future.py

# Landsat Collection 2 NDVI trend surface — free, no account required (uses AWS Earth Search)
# Computes per-pixel OLS slope over the full archive (1985–present)
python scripts/ingest/download_landsat.py --region ethiopia

# FAO GAEZ v5 crop suitability and climate-only layers (~19MB for all crops) — free, no account required (FAO public bucket)
python scripts/ingest/download_gaez.py

# GAEZ v4 agro-climatic constraint tables (FAO & IIASA 2021, Appendix 5-1) — required for wheat and maize; CC BY-NC 4.0 (non-commercial), so downloaded, never shipped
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

# Output (real run, December 2026):
# Groundshift — Describe phase
#   crop:    coffee
#   region:  ethiopia
#   baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; dry_months: months with rainfall below 0.5 × ET0 (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73); ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms)
#   caveats:
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#   cells:   6015 scored, 1430 viable (score > 0)
#   score:   min=0.000  mean=0.117  max=1.000
#
#   calibration anchors:
#     cells: where the crop is grown, from Monfreda et al. (2008) harvested area, circa 2000 (census 1997-2003), irrigated and rain-fed together; the whole box where its census cannot place the crop
#     [origin_center] Yirgacheffe / Sidama: 0.608  (expected >= 0.70)  *** ALERT ***
#       cells at 991-2263 m only (43 cells); whole band: the crop map has only national statistics for coffee here, so it cannot place the crop within the band
#     [production_reference] Colombia Huila: n/a (outside region)  (expected >= 0.60)
#     [stress_reference] Central America Pacific Coast: n/a (outside region)  (stress reference — no floor)

# Choose the baseline period: 1970-2000 is WorldClim's published normals;
# other periods need download_worldclim_historical.py --period START-END first
groundshift run --crop coffee --region ethiopia --phase describe --baseline 2001-2020

# Add Sentinel-2 imagery divergence (requires sentinel2_ndvi.tif in data/sentinel2/)
groundshift run --crop coffee --region ethiopia --phase describe --imagery sentinel2

# Additional output line:
#   divergence (climate − observed):  min=-0.412  mean=0.118  max=0.631

# Add Landsat historical NDVI trend (requires landsat_ndvi_trend_ethiopia.tif in data/landsat/)
groundshift run --crop coffee --region ethiopia --phase describe --imagery landsat

# Additional output line:
#   trend (NDVI/year):  mean=-0.0021  declining=412  improving=243 cells

# Compare with FAO GAEZ v5 (requires download_gaez.py; crops GAEZ does not model, like wine grape, are skipped)
groundshift run --crop coffee --region ethiopia --phase describe --gaez

# Additional output lines (real run, default baseline):
#   GAEZ v5 (1981–2000, low input, rain-fed; diff = Groundshift - GAEZ):
#     suitability index, soil and terrain included:  r=0.593  mean diff=+0.099  mean |diff|=0.104  (6015 cells)
#     climate only, agro-climatic constraints (fc0):  r=0.638  mean diff=+0.007  mean |diff|=0.094  (6015 cells)

# Use ERA5 reanalysis instead of WorldClim baseline. ERA5 carries annual temperature,
# rainfall and altitude only, so it serves profiles that score just those (e.g. olive);
# every other crop needs a WorldClim baseline
groundshift run --crop olive --region ethiopia --phase describe --source era5

# Predict future suitability under both SSP scenarios for three 20-year periods
# (requires download_worldclim_future.py). Choose models with --gcm MODEL [MODEL ...]
groundshift run --crop coffee --region ethiopia --phase predict

# Output (real run, December 2026):
# Groundshift — Predict phase
#   crop:    coffee
#   region:  ethiopia
#   climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; dry_months: months with rainfall below 0.5 × ET0 (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73); ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms)
#   caveats:
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#
#   [ssp245 / 2021-2040]  min=0.000  mean=0.132  max=1.000  viable=1611 cells
#   [ssp245 / 2041-2060]  min=0.000  mean=0.137  max=1.000  viable=1648 cells
#   [ssp245 / 2081-2100]  min=0.000  mean=0.137  max=1.000  viable=1703 cells
#   [ssp585 / 2021-2040]  min=0.000  mean=0.136  max=1.000  viable=1648 cells
#   [ssp585 / 2041-2060]  min=0.000  mean=0.142  max=1.000  viable=1704 cells
#   [ssp585 / 2081-2100]  min=0.000  mean=0.127  max=1.000  viable=1498 cells
#
# More viable cells does not mean coffee gains: today's growing areas lose
# suitability while cooler highlands open up (see Prescribe's loss zones).

# Prescribe — change surfaces (projected minus current), opportunity and loss zones
# (requires WorldClim baseline and download_worldclim_future.py)
groundshift run --crop coffee --region ethiopia --phase prescribe

# Output (real run, December 2026):
# Groundshift — Prescribe phase
#   crop:    coffee
#   region:  ethiopia
#   baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; dry_months: months with rainfall below 0.5 × ET0 (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73); ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; dry_months: months with rainfall below 0.5 × ET0 (FAO agro-ecological zoning growing period, FAO 1996 Soils Bulletin 73); ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
#   water:   rain-fed (default; --water irrigated for irrigated farms)
#   caveats:
#     - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
#   plugins: none
#
#   [ssp245 / 2021-2040]  gaining= 809  losing= 369  mean_delta=+0.012
#   [ssp245 / 2041-2060]  gaining= 861  losing= 412  mean_delta=+0.018
#   [ssp245 / 2081-2100]  gaining= 877  losing= 506  mean_delta=+0.017
#   [ssp585 / 2021-2040]  gaining= 860  losing= 378  mean_delta=+0.016
#   [ssp585 / 2041-2060]  gaining= 916  losing= 434  mean_delta=+0.023
#   [ssp585 / 2081-2100]  gaining= 935  losing= 692  mean_delta=+0.007
#
#   opportunity zones (emerging — currently low suitability, meaningfully gaining):
#   [ssp245 / 2021-2040]   190 cells  confidence=low
#   [ssp245 / 2041-2060]   308 cells  confidence=low
#   [ssp245 / 2081-2100]   336 cells  confidence=low
#   [ssp585 / 2021-2040]   274 cells  confidence=low
#   [ssp585 / 2041-2060]   362 cells  confidence=low
#   [ssp585 / 2081-2100]   328 cells  confidence=low
#
#   loss zones (currently viable, meaningfully declining):
#   [ssp245 / 2021-2040]    46 cells  confidence=low
#   [ssp245 / 2041-2060]   244 cells  confidence=low
#   [ssp245 / 2081-2100]   337 cells  confidence=low
#   [ssp585 / 2021-2040]    36 cells  confidence=low
#   [ssp585 / 2041-2060]   273 cells  confidence=low
#   [ssp585 / 2081-2100]   530 cells  confidence=low
#
#   transition suggestions (crops with most similar climate envelopes):
#     1. Tea                   overlap=0.87
#     2. Olive                 overlap=0.39
#     3. Wine Grape            overlap=0.12
#     4. Cacao                 overlap=0.00
#     5. Maize                 overlap=0.00
#     6. Wheat                 overlap=0.00
#
#   context (not scored):
#     land tenure: adults who think it likely they could lose the right to use their home or other property against their will in the next five years (Prindex round two (2023-2024), CC BY-NC 4.0; national, not farmland only)
#       Ethiopia: 21% (914 adults surveyed)
```

### Run tests

```bash
pytest                   # full suite (unit + integration)
pytest -m unit           # unit tests only (no data files required)
pytest -m integration    # requires WorldClim data on disk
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

Groundshift is built under strict TDD discipline. Every pipeline component has tests before implementation. Every data transformation is validated at ingestion and output. Confidence surfaces are first-class outputs — the platform is honest about what it knows and what it is estimating.

AI-assisted development (Claude Code) is used throughout, operating under the same TDD discipline: no untested code merges regardless of how it was generated.

See [TDD_CONTRACT.md](TDD_CONTRACT.md) for the evidence base behind this discipline, including bugs caught and prevented in real development sessions on this codebase.

---

## Known Limitations

Groundshift's outputs are only as good as its crop profiles, and the current profiles have a known weakness. Read results with these in mind.

- **Annual-average climate misses growing-season stress.** Unrevised crop profiles still score mean annual temperature, annual precipitation and altitude. That works poorly for crops grown in one season of a strongly seasonal climate. Maize has been revised (December 2026): it now scores warmest-quarter temperature with FAO Ecocrop thresholds, and Iowa went from 0.00 to 1.00 (GAEZ v5: 0.82). It was revised again (December 2026) to GAEZ v4's own maize: three crop types (tropical lowland, tropical highland, temperate and subtropical), each on its temperature profile and heat units, judged on GAEZ's crop water balance, with too much rain judged by GAEZ's agro-climatic constraints (the yield lost to pests, diseases and wet fields as the wet season lengthens) in place of Ecocrop's 1,800 mm ceiling. Agreement with GAEZ v5's climate-only layer rose in Ethiopia from r=0.76 to 0.86, in Colombia from 0.46 to 0.62 and in Central America from 0.45 to 0.61, where the ceiling had cut maize out of the humid lowlands (mean difference −0.45, now +0.01). Colombia now runs high (+0.27), mostly where GAEZ v5 gives maize no calendar at all, by a rule its published tables do not give ([ARCHITECTURE.md](docs/ARCHITECTURE.md)). The losses depend on how the crop is farmed: low inputs by default, as most smallholders farm, or `--inputs intermediate` or `high`. Wine grape followed: it now scores Jones's growing-season temperature (April–October north, October–April south) and Ecocrop rainfall, and Bordeaux went from 0.41 to 0.82, Mosel from 0.00 to 0.75. Olive's rainfall is now cited; its temperature stays declared uncited until a source is found. Wheat now uses FAO Ecocrop's planting-window method (Recocrop, Hijmans): the best 120-day season, every half-month within Ecocrop's wheat temperatures, plus Ecocrop annual rainfall. In Ethiopia it agrees with GAEZ v5 at r=0.570 (was 0.552), and at r=0.641 with GAEZ's climate-only layer; Beauce scores 0.73, the Pampas 0.85, Arsi in the Ethiopian highlands 0.76. Winter wheat (sown in autumn, dormant through winter, needing cold to flower) is scored by GAEZ v4's test for winter crops: some days below 5 °C, at most 200, not colder than −8 to −11 °C, or colder under snow (down to −22 °C under deep snow; Fischer et al. 2002), enough cold to vernalize, then enough warmth after it. Each cell takes the better of the two seasons, as GAEZ v4's wheat does. Kansas went from 0.20 to 0.81, Henan from 0.20 to 0.78, Anatolia (Karacadağ) from 0.18 to 0.52; places without winters, and Ethiopia, are unchanged. Snow cover was added later (December 2026): on the winter test the Volga around Saratov went from 0.46 to 0.97 and the southern Urals around Orenburg from 0.00 to 0.98, with the belts above unchanged. Lowland cells whose January stays above 5 °C get no winter wheat under GAEZ's rule, even where farmers sow in autumn: a quarter of the Karacadağ box (32 of 135 cells). GAEZ v4's wheat includes a sub-tropical type for places like these, sown as temperatures fall and grown through a mild winter, and Groundshift now scores it too (December 2026), with GAEZ v4's own numbers: no day below 5 °C, a calendar of 105 to 150 days started as temperatures fall, limits on its days in each 5 °C band, and not in the tropical lowland. Each cell takes the best of the three seasons. Those 32 cells went from 0.16 to 0.39 (GAEZ v5: 0.31), the Punjab from 0.34 to 0.38, the Pampas from 0.85 to 0.86; the winter belts, Ethiopia (r=0.570) and places wheat cannot grow are unchanged. GAEZ v5 itself reaches those 32 cells mostly through winter wheat (median 1,859 kg/ha; its sub-tropical wheat, a median of 0): its AgERA5 climate is 0.7 °C colder there than WorldClim, enough for a median of about 48 days a year below 5 °C (GAEZ's LGPt5). The whole Karacadağ box went from 0.52 to 0.57, where GAEZ v5 gives 0.27: the difference is in its 103 upland cells, which the winter test passes almost everywhere and which scored 0.63 there against GAEZ v5's 0.26 (0.74 with the crop water balance below). GAEZ's climate-only layer gives those upland cells 0.78, so the gap is GAEZ's soil and terrain, which Groundshift does not model, not climate. Wheat's water is now judged by GAEZ v4's own crop water balance (December 2026): day by day through each season, the rain and stored soil water against the crop's need (FAO-56), and the yield lost to the shortfall by stage (GAEZ's water-stress factor). It replaces the lower side of Ecocrop's annual rainfall, which cannot tell whether the rain falls while the crop grows; the upper side still judges too much rain. Across 16 wheat places, agreement with GAEZ v5's climate-only layer rose from r=0.43 to 0.82. The winter-rain lands gain most: NE Syria went from 0.13 to 0.61, Western Australia's wheatbelt from 0.37 to 0.97, Poltava from 0.49 to 0.69, the whole Karacadağ box from 0.57 to 0.72 (GAEZ's climate-only layer: 0.80; its lowland 0.67, its upland 0.74, against 0.89 and 0.78). Henan went the other way, from 0.78 to 0.43: most of its rain falls in the summer monsoon, after the wheat is harvested. In Ethiopia r with GAEZ v5 is 0.591 (climate-only: 0.668). Wheat was then revised again (December 2026) to GAEZ v4's own four wheat types. GAEZ's spring wheat replaced Ecocrop's planting window. GAEZ's tropical highland wheat, which GAEZ also grows in central India's tropical lowland where nights are cool enough, joined winter and sub-tropical wheat. Winter wheat is kept to the subtropics and temperate zone, no wheat grows on permafrost (GAEZ's frost index), and too much rain is judged by the agro-climatic constraints, as maize's is. Agreement with GAEZ v5 in Ethiopia rose to r=0.708 (climate-only: 0.852) and with its climate-only layer across India from 0.56 to 0.88. Weighted by where wheat is grown, India went from 0.31 to 0.46 (GAEZ v5: 0.65), Madhya Pradesh's Malwa plateau from 0.23 to 0.55 (0.62). The Ethiopian and Kenyan highlands now run above GAEZ v5 (Arsi 0.95 against 0.75), where our growing period is shorter than GAEZ's, so our wet-season losses are smaller. `--rainfall annual` gives the Ecocrop rainfall result; [ARCHITECTURE.md](docs/ARCHITECTURE.md) gives the method, its deviations and how its gap with GAEZ was measured. Cacao was revised last (December 2026) to GAEZ v4's own cocoa, its common and hybrid types, the first perennial here: scored over the year on heat units, on its days in each 5 °C band (none below 15 °C) and on relative humidity, which GAEZ limits for cocoa (annual mean 0.70–0.85 best, driest month 0.50–0.80) and Groundshift reads from WorldClim's vapour pressure, held at 1970–2000 for every period because neither WorldClim's historical weather nor its projections give it. A growing period under 270 days lowers the yield by GAEZ's rule for perennials (Table 4-1), and too much rain is judged by the agro-climatic constraints. Weighted by where cocoa is grown (with the Penman-Monteith evaporation below), Côte d'Ivoire and Ghana score 0.68 against GAEZ v5's climate-only 0.51 (the unrevised profile scored 0.17; agreement across cells r=0.67, was 0.44), Nigeria and Cameroon 0.89 (0.56), Bahia 0.75 (0.62); across six cocoa regions r is 0.51 to 0.81. Humidity keeps cocoa out of the northern savanna, where the Harmattan dries the air: northern Ghana scores 0.65 without it and 0 with it, as GAEZ v5 does. Groundshift runs above GAEZ v5 in every cocoa region. GAEZ v5 cuts cocoa further as the dry season lengthens, by a rule its documentation does not give and Groundshift does not copy; part of the rest is the wet season's losses, which ours rate lower ([ARCHITECTURE.md](docs/ARCHITECTURE.md)). Evaporation (reference ET0) became FAO-56 Penman-Monteith last (December 2026), the method GAEZ uses, in place of Hargreaves's estimate from temperature alone, which stays an option in `climate_variables.yaml`. WorldClim gives radiation, wind and humidity only as 1970–2000 normals, so they are held for every period, each with its own temperatures, and every result that reads ET0 says so. ET0 fell where it is humid and cloudy, and maize in Colombia came closer to GAEZ v5's climate-only layer (r=0.62 to 0.78, mean difference +0.27 to +0.15); it rose where it is dry and windy (Kansas wheat 0.76 to 0.69). Weighted by where wheat is grown, India went from 0.46 to 0.55 (GAEZ v5: 0.65); coffee's anchors still alert (Sidama 0.61, below 0.70).
- **Irrigated runs do not assess water supply.** `--water irrigated` scores heat and frost and drops rainfall; whether rivers, snowmelt or groundwater will keep supplying the water is a separate question (a groundwater check for irrigated runs is a plugin idea; the GRACE plugin was retired). Runs are rain-fed by default, and calibration anchors are judged only in runs of their own water regime: Punjab wheat (irrigated) scores 0.99 in an irrigated run and is not judged in rain-fed ones. Mendoza's box reaches into the high Andes, so even irrigated it averages 0.53 (its top quarter scores 1.00).
- **Transition suggestions compare only the thresholds two crops share.** A crop scored by its seasons (wheat, maize) is compared with others on annual rainfall alone.
- **Averaged rainfall misses drought timing.** Wheat and maize are now judged by a crop water balance through their seasons (above); the other crops still score annual rainfall, and the same balance can serve them once their GAEZ parameters are written into their profiles. The balance spreads each month's rain evenly over its days, so it sees the season's water but not single dry spells or a failed year. Maize's semi-arid stress reference (Brazil's Nordeste) shows it: its real limit is erratic, short rains, yet it scores 0.94 where maize is grown (0.99 on annual rainfall), as its average rains suffice for a short cycle. GAEZ v5's climate-only layer gives the same box 0.90 against Groundshift's 0.89. GAEZ's rule for rain that varies from year to year (its constraint 'a') is for exactly this case, but GAEZ v4 does not apply it, and neither does Groundshift.
- **"Current" means 1981–2000 by default.** That is FAO GAEZ v5's historical period, chosen so results compare directly with GAEZ. The climate has moved since then, so some of the change Predict projects may already have happened. In Ethiopia, 2001–2020 is 0.5 °C warmer and 47 mm wetter than 1981–2000 on average. With its dry season scored, coffee suitability changes little on average (−0.002 above 2000 m), while 27% of the cells suitable in 1981–2000 score lower. Every output prints its baseline so this is never hidden; `--baseline 2001-2020` (or any period up to 2021) gives the more recent picture. The crop-revision figures below were measured on the 1970–2000 baseline.
- **No CO₂ effect.** The climate envelope scores temperature and rainfall only. Higher CO₂ (about 425 ppm in 2026) can change how crops respond to heat and drought; some experiments suggest it helps coffee tolerate heat. Groundshift does not model this.
- **Calibration anchors flag the problem.** On real data, 13 of the 14 origin and production anchors currently raise an alert. Some point at the limitation above; others at anchor boxes that average in unsuitable terrain, or at irrigated reference regions a rain-fed envelope cannot score.
- **Projections are provisional until a crop's profile is revised.** Revised so far (December 2026): maize, coffee (optimum from the coffee literature, viable limits from FAO Ecocrop) and tea (the same, plus a cited heat limit on the warmest month's maximum temperature). With the revised coffee profile, today's Ethiopian coffee areas lose suitability while cooler highlands gain it, which matches the direction of published work (Moat et al. 2017, *Nature Plants*). The old profile showed almost no loss. For tea, the heat limit puts 20–55% of East Africa's current tea area at risk by 2041–2100, depending on scenario; Ecocrop's thresholds alone showed none. For other crops, treat Predict and Prescribe output as a test of the pipeline, not a finding.

Every output names the climate data that produced it: the `baseline:` line (Describe, Prescribe) and the `climate:` line with its models (Predict, Prescribe). Quote results with those lines attached.

**How defaults are chosen.** Users can choose climate models, data sources and crop profiles. The defaults follow a stated rule rather than "newest" or "most alarming": standard, openly published sources used by bodies such as FAO (FAO Ecocrop thresholds, WorldClim climate, the climate models FAO GAEZ v5 uses), overridden only by a crop-specific published source that can be quoted, with each threshold citing its own. A source's age is recorded, not used as a verdict: older and newer work can both be right or wrong.

---

## Data Sources

| Data | Source | License | Status |
|---|---|---|---|
| Climate normals (1970–2000) and historical monthly weather (1960–2021) | WorldClim v2.1 (historical from CRU-TS 4.06) | CC BY 4.0 | ✓ Integrated |
| Recent observed climate (2015–present) | ERA5 (Copernicus/ECMWF) | Copernicus licence | ✓ Integrated |
| Climate projections (Predict, Prescribe) | WorldClim 2.1 CMIP6 downscaled (Fick & Hijmans 2017; CMIP6 modelling groups) | CC BY 4.0 | ✓ Integrated |
| Perceived land tenure insecurity, national (Prescribe context) | Prindex round two, 2023–2024 | CC BY-NC 4.0 (non-commercial) | ✓ Integrated |
| Crop suitability and agro-climatic reference (benchmark only) | FAO GAEZ v5 (FAO & IIASA) | CC BY 4.0 | ✓ Integrated |
| Agro-climatic constraints: yield lost to wetness and frost, by crop type (maize) | FAO & IIASA 2021, GAEZ v4 Model Documentation, Appendix 5-1 | CC BY-NC 4.0 (non-commercial; downloaded, never shipped) | ✓ Integrated |
| Where crops are grown (calibration anchors) | Monfreda, Ramankutty & Foley 2008 (EarthStat), via UC Davis | Research, study or teaching; no re-release without permission | ✓ Integrated |
| Satellite imagery | Sentinel-2 (AWS Earth Search) | CC BY 4.0 | ✓ Integrated |
| Historical NDVI trend | Landsat Collection 2 (AWS Earth Search) | Public domain | ✓ Integrated |
| Soil properties | SoilGrids 250m (ISRIC) | CC BY 4.0 | Planned |
| Surface water | JRC Global Surface Water | CC BY 4.0 | Planned |
| Smallholder farm locations | SPAM 2020 (IFPRI) | CC BY 4.0 | Planned |

---

## License

MIT License. See LICENSE for details.

Data sources carry their own licenses — see the table above for status and attribution requirements.

---

## Contributing

Groundshift welcomes contributions, especially crop profiles, regional data integrations, and plugin implementations. Please read [PLUGIN.md](docs/PLUGIN.md) before writing any plugin code, and ensure full test coverage accompanies any submission.

Open an issue before beginning significant work — coordination avoids duplication.

---

## Project Status

Active development. The Describe, Predict, and Prescribe phases are complete and runnable end-to-end. Describe covers climate envelope scoring, calibration anchor monitoring, Sentinel-2 NDVI divergence, and Landsat historical trend detection. Predict covers CMIP6 projections under SSP2-4.5 and SSP5-8.5 through 2100. Prescribe computes signed delta surfaces, detects opportunity and loss zones with dynamic confidence tiers (low/medium/high based on signal agreement across CMIP6, Landsat, and Sentinel-2), and ranks alternative crops by climate envelope overlap. The REST API covers crops, regions, emerging zones, runs, packages (MBTiles download), transition recommendations, and plugin availability. Both offline delivery formats for CivTAK are complete: `export_mbtiles.py` (raster tiles) and `export_kmz.py` (polygon overlays). No plugin changes a score: six climate plugins and the cooperative access plugin were retired in December 2026 (docs/PLUGIN.md says why). Prescribe shows land tenure (Prindex) as cited context beside its recommendations. Any phase can write its results as GIS files (`--out`) for QGIS, ArcGIS Pro or any GIS, each layer carrying the run's provenance, and a QGIS plugin runs Groundshift and loads them as styled layers. Seven crop profiles active: coffee (arabica), tea, cacao, maize, wine grape, olive, wheat.

| Component | Status |
|---|---|
| Core models (BoundingBox, TimeRange, LayerData, PluginMetadata) | ✓ Complete |
| SuitabilityModifier (factor_value, probability, confidence as DataArrays) | ✓ Complete |
| SuitabilityResult (score, confidence as DataArrays) | ✓ Complete |
| DescribeResult (suitability + divergence) | ✓ Complete |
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
| WorldClimSource (1970–2000 published normals) | ✓ Complete |
| MonthlyClimateSource + WorldClim historical provider (any period 1960–2021; default 1981–2000) | ✓ Complete |
| ERA5Source (2015–present reanalysis) | ✓ Complete |
| ImagerySource ABC | ✓ Complete |
| Sentinel2Source (NDVI from pre-computed GeoTIFF) | ✓ Complete |
| compute_divergence (climate score − normalized NDVI) | ✓ Complete |
| Calibration anchor model + loader + scorer | ✓ Complete |
| Regions resolver (Ethiopia, Colombia, Central America) | ✓ Complete |
| DescribePhaseRunner (climate + optional imagery, returns DescribeResult) | ✓ Complete |
| WorldClimFutureSource (WorldClim CMIP6 downscaled; user-chosen models, averaged) | ✓ Complete |
| PredictPhaseRunner (SSP2/SSP5 × 2021–40/2041–60/2081–2100, returns PredictResult) | ✓ Complete |
| PrescribePhaseRunner (delta surfaces from DescribeResult + PredictResult) | ✓ Complete |
| GainZoneDetector (emerging cells: low current suitability + positive delta; dynamic confidence tiers) | ✓ Complete |
| LossZoneDetector (declining cells: high current suitability + negative delta; dynamic confidence tiers) | ✓ Complete |
| TransitionRecommender (Jaccard envelope overlap across candidate crop profiles) | ✓ Complete |
| LandsatSource (file-backed ImagerySource, OLS trend slope GeoTIFF) | ✓ Complete |
| CLI (`groundshift run --crop --region --phase --source --baseline --imagery`) | ✓ Complete |
| GIS files (`--out`: GeoTIFF grids and GeoPackage anchors carrying the run's provenance; opened in QGIS 3.20, not yet tested in ArcGIS Pro) | ✓ Complete |
| QGIS plugin (`qgis_plugin/`; tested on QGIS 3.20, Windows; `python -m scripts.build_qgis_plugin` builds the zip) | ✓ Complete (experimental) |
| ArcGIS Pro toolbox | Planned |
| Raster utility (geodataframe_to_modifier) | ✓ Complete |
| WorldClim download script | ✓ Complete |
| ERA5 download script | ✓ Complete |
| Sentinel-2 download script (AWS Earth Search, free, no auth) | ✓ Complete |
| CMIP6 download script (Pangeo/Google Cloud, free, no auth) | ✓ Complete |
| Landsat download script (AWS Earth Search, free, no auth; OLS trend) | ✓ Complete |
| REST API — GET /api/v1/crops, GET /api/v1/crops/{id} | ✓ Complete |
| REST API — GET /api/v1/regions, GET /api/v1/regions/{id} | ✓ Complete |
| REST API — GET /api/v1/crops/{id}/emerging (pre-computed results, ?region= filter) | ✓ Complete |
| Emerging zone export script (`scripts/export_emerging.py --crop --region`) | ✓ Complete |
| REST API — GET /api/v1/runs (?crop_id= and ?region_id= filters) | ✓ Complete |
| MBTiles export script (`scripts/export_mbtiles.py` — CivTAK offline delivery, TMS y-flip) | ✓ Complete |
| REST API — GET /api/v1/packages, GET /api/v1/packages/{crop_id}/{region_id} (streams MBTiles) | ✓ Complete |
| REST API — GET /api/v1/crops/{id}/transitions (Jaccard envelope overlap ranking) | ✓ Complete |
| KMZ export script (`scripts/export_kmz.py` — CivTAK polygon overlay, stdlib only) | ✓ Complete |
| Plugin contract enforced: phases, the run's own period and scenario, data named with every score (`plugins:`) | ✓ Complete |
| Frost, drought, heat, phenology, coffee leaf rust and groundwater plugins | Retired December 2026 (docs/PLUGIN.md) |
| Cooperative access plugin | Retired December 2026 (docs/PLUGIN.md) |
| Land tenure context in Prescribe (Prindex national shares; reproduces Prindex's published 23% and Madagascar 19%) | ✓ Complete |
| Plugin auto-registry (`build_plugin_registry` — data-presence-based wiring, zero config) | ✓ Complete |
| Mutation audit script (`scripts/mutation_audit.py` — operator-flip survivor reporting) | ✓ Complete |
| REST API — GET /api/v1/plugins (availability status for all known plugins) | ✓ Complete |

*Built with the belief that information equity is a precondition for climate adaptation justice.*
