# Groundshift — Usage Guide

This guide has two parts. Jump to the one that fits you.

- **[Part 1 — For Cooperative and Smallholder Partners](#part-1--for-cooperative-and-smallholder-partners):** Plain-language explanation of what Groundshift produces, what the numbers mean, and what questions to ask your technical partner.
- **[Part 2 — For Field Agronomists and NGO Staff](#part-2--for-field-agronomists-and-ngo-staff):** How to install, run, and interpret results; common workflows; API and offline package delivery.

---

## Part 1 — For Cooperative and Smallholder Partners

### What Groundshift Does

Groundshift is a tool that reads climate data and satellite images to tell you where a crop can grow well — today and in the future.

Think of it as a set of three questions asked for a specific crop in a specific region:

1. **Where are we now?** — How well does the current climate match what this crop needs? And does what farmers and satellites are actually seeing on the ground agree with that picture?

2. **Where are we heading?** — Under two different scenarios for future greenhouse gas emissions, how will suitability change by 2040, 2060, and 2100?

3. **What should we do?** — Which areas are emerging as opportunities? Which are declining and need support? And for farmers who need to transition, which other crops are projected to suit the land they are losing?

Groundshift does not tell farmers what to do. It surfaces the information that NGOs, cooperatives, and extension officers need to support better decisions.

---

### Understanding the Suitability Score

Every cell on the map has a **suitability score** between **0.0 and 1.0**.

| Score range | What it means |
|---|---|
| **0.8 – 1.0** | Excellent conditions — every climate factor the crop is scored on is close to ideal |
| **0.5 – 0.8** | Good conditions — one or more factors are somewhat off-optimal but the crop is viable |
| **0.1 – 0.5** | Marginal conditions — the crop can survive but yields and quality will be limited |
| **0.0** | Outside the viable range — this location cannot support this crop under current conditions |

A score does not tell you about soil quality, outbreaks of pests and disease, or market access — it tells you whether the *climate* is right. (For wheat, maize, cacao and coffee, the climate includes the yield that pests, diseases and wet fields take in a long wet season, as FAO's GAEZ counts it.) Other factors matter, but climate is the gate.

---

### What a Typical Report Looks Like

Your technical partner will run Groundshift and share output that looks something like this for a coffee analysis in Ethiopia:

```
Groundshift — Describe phase
  crop:    coffee
  region:  ethiopia
  baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
  arabica coffee: GAEZ v4 arabica coffee (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial scored over the year, on heat units above 0 °C (5500-8000 best) and on its days in each 5 °C class of the year, and on relative humidity: the annual mean and the lowest monthly mean, by GAEZ's Type A function; not in the subtropics, not in the temperate, not in the boreal, not in the arctic; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), (min(LGP, 270) - 60) / 180, at most 1; wetness and frost: GAEZ v4 agro-climatic constraints, Coffee arabica
  water balance: GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.5) against the reference crop's need, Kc x ET0; its growing period, days above 5 °C with ETa at least 0.4 of ETm, sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, 1 = no loss to a short growing period
  agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (GAEZ's LGP from the reference water balance, and its equivalent from annual rainfall over ET0), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
  caveats:
    - dry season: not scored (judged only through GAEZ v4's published rule, the growing period's harvest-index adjustment (Table 4-1), which marks down a dry season that is too long. Arabica's need for a short dry spell to flower is not scored: Sys, van Ranst, Debaveye & Beernaert (1993), as tabled in Grüter et al. (2022), PLoS ONE 17(1):e0261976, Table 1, rate 1-4 months with rainfall under half of PET best, 0 and 5 moderately suitable, 6 marginal and more not suitable. GAEZ has no such rule. Scored beside its growing period, the long side judged the same dryness twice: Ethiopia's mean score halved (0.16 to 0.09, December 2026).)
    - arabica coffee: daily temperatures are interpolated from monthly means, as GAEZ reads its temperature profiles, so cold snaps and heat waves are not seen; relative humidity is the same for every period (its source is named with the climate data), so a change in humidity, past or projected, is not seen
    - water balance: rain is the month's total spread evenly over its days, which lengthens the growing period where rain falls in storms; the soil holds a reference 100 mm, as GAEZ's reference balance does, whatever the real soil holds; GAEZ's matching leaf-area adjustment (Table 4-1) acts through its biomass model and is not applied
    - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; the growing period is counted on rain spread evenly over each month, which lengthens it where rain falls in storms; yield lost to rainfall varying from year to year (GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it
    - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
  plugins: none
  cells:   6015 scored, 1710 viable (score > 0)
  score:   min=0.000  mean=0.163  max=0.823

  calibration anchors:
    cells: where the crop is grown, from Monfreda et al. (2008) harvested area, circa 2000 (census 1997-2003), irrigated and rain-fed together; the whole box where its census cannot place the crop
    [origin_center] Yirgacheffe / Sidama: 0.735  (expected >= 0.70)
      cells at 991-2263 m only (43 cells); whole band: the crop map has only national statistics for coffee here, so it cannot place the crop within the band
    [production_reference] Colombia Huila: n/a (outside region)  (expected >= 0.60)
    [stress_reference] Central America Pacific Coast: n/a (outside region)  (stress reference — no floor)
```

Here is what each line means:

- **baseline** — The climate data behind every number below, and the years it averages. By default "current" means 1981–2000, the same period FAO's GAEZ uses, so the two can be compared; today is already warmer. Your technical partner can choose a more recent period (for example 2001–2020). If someone shows you results without this line, ask for it.
- **cells: 6015 scored, 1710 viable** — The region was divided into a grid. Of 6,015 cells, only 1,710 currently have climate conditions that can support coffee at all.
- **score: mean=0.163** — Averaged across the whole region (including zero-score unsuitable areas), the mean is low. This is expected — Ethiopia has a wide range of elevations and climates, most of which are not coffee country.
- **score: max=0.823** — The best cell in this region. Coffee's scores top out near 0.82 at low inputs, as in FAO's GAEZ: even where temperature and rain suit it, a long wet season costs some yield to pests and disease, which low-input farming does not fully prevent.
- **calibration anchors** — An anchor is a place where the crop is known to grow well. A score above the alert threshold (0.70 for an origin center, 0.60 for a production zone; Groundshift's own floors, not taken from a published source) means no alarm. A score below it means the model disagrees with what farmers already do there: either the model is missing something, or something important is changing.
- **cells** — Which cells an anchor is judged on. Where a crop map can say where the crop is grown inside the anchor's box, the score is weighted by harvested area, so mountains or desert inside the box don't count against it. Where the map has only national statistics, as for coffee in Ethiopia, it can't place the crop, so the whole box is judged and the line under the anchor says so. Some anchors are also limited to a published elevation range: Sidama is judged only at 991–2,263 m, the range of the coffee farms surveyed by Moat et al. (2017).
- **Yirgacheffe / Sidama: 0.735** — A real result, above its 0.70 floor, so no alert.

**Note (December 2026):** Sidama's anchor used to be a 3°×4° box that took in the dry Borana plateau, the Rift Valley floor and the Bale highlands, where no coffee grows; it scored 0.32. It is now drawn around the Sidama and Gedeo zones and judged only at the elevations where coffee was surveyed, and scored 0.61 (0.55 before evaporation was computed by Penman-Monteith, December 2026). That alert pointed at the model rather than the map: in those 43 cells, rainfall below the old 1,200 mm optimum, cool nights and dry months each held some cells below 0.70. Scored as FAO's GAEZ scores arabica (December 24, 2026), Sidama scores 0.74 and the alert is gone.

---

### What a Calibration Anchor Is

Groundshift cross-checks its results against **calibration anchors** — named zones with known, documented real-world status.

| Anchor type | What it is | What to watch for |
|---|---|---|
| **Origin center** | A historically documented zone where this crop originated or reached peak quality | Scores should stay above 0.70. A decline is a meaningful signal. |
| **Production reference** | An active, commercially productive zone where the crop is grown at scale today | Scores should stay above 0.60. A decline warrants investigation. |
| **Stress reference** | A zone where real-world climate stress is already documented | Scores should be *low and declining*. A *high* score here may mean the model is missing something; the report shows it but does not raise an alert. |

When an origin or production anchor drops below its expected minimum, the report will show `*** ALERT ***`. This does not mean the model is broken — it may mean the climate in that region is genuinely changing. That distinction matters and requires agronomic judgement to interpret.

---

### Reading a Future Projection

A Predict phase run shows suitability under future climate scenarios (an excerpt: the full output gives every projection, with its minimum and maximum):

```
Groundshift — Predict phase
  climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
  [ssp245 / 2021-2040]  mean=0.151  viable=1613 cells
  [ssp245 / 2081-2100]  mean=0.113  viable=1353 cells
  [ssp585 / 2081-2100]  mean=0.064  viable=872 cells
```

- **ssp245** — a moderate emissions scenario (current policies roughly maintained)
- **ssp585** — a high emissions scenario (limited climate action)
- **2021-2040** etc. — each projection is a 20-year average, not a single year.
- **The `climate:` line** says which climate data and models produced these numbers. Different models give different futures. If someone shows you a projection without this line, ask for it.
- **The difference between ssp245 and ssp585** in the same period is the estimated effect of emissions choices on this crop in this region.

**Read viable cells with care.** A count of viable cells says how much of the region could grow the crop, not whether your farm can. In this run it falls from 1,710 today to 872 by 2081–2100 under ssp585, while some places gain; the Prescribe phase's *loss zones* and *opportunity zones* show where. Not every crop profile has been revised yet (coffee, tea, wine grape, maize, wheat and cacao have, December 2026; olive's temperature limits are still uncited): ask your technical partner whether yours has before acting on a projection.

---

### Opportunity Zones and Loss Zones

The Prescribe phase identifies two types of areas:

**Opportunity zones** — places that are currently too cold or otherwise unsuitable for the crop, but are expected to gain suitability as temperatures rise. These are *not* a recommendation to expand farming immediately — they are signals worth watching and investigating on the ground.

**Loss zones** — places that are currently viable but are projected to decline meaningfully. Farmers in these zones are the highest priority for early transition support.

Each zone has a **confidence tier**:

| Confidence | What it means |
|---|---|
| **Medium** | The climate projections and the Landsat vegetation trend since 1985 in the zone's own cells point the same way (greening for an opportunity zone, browning for a loss zone), by the rule the report names |
| **Low** | Climate projections only: no Landsat trend was given (`--imagery landsat`), or the zone's cells are not trending its way |

How strong a trend must be to count is a choice, and the report names the one it used. By default a trend counts only if it is unlikely to be chance (a standard statistical test, at 5%). Other rules can be chosen: any trend that points the right way, one larger than the uncertainty in how the satellites are joined up, or that and the test together. The first is not the default because it agrees about half the time even where there is no trend at all. Nobody yet knows which rule matches what happens on the ground. You might: your partner can run the same zones under each rule, and your observations from the field are what will decide between them. A trend that agrees fits a change in climate but does not prove one: irrigation, grazing and clearing change vegetation too. Sentinel-2 does not count. Its divergence from the climate score is mapped by Describe, but it reads negative wherever a crop scores low (bare ground already sits mid-scale), so it agreed with every opportunity zone and no loss zone, whatever the satellite saw: for all seven crops over Ethiopia, December 2026. There is no **High** tier until there is a sound second test.

A low-confidence opportunity zone does not mean it is wrong: it means there is not yet observational evidence that supports it. Medium-confidence loss zones, where the projections and the zone's own vegetation trend agree, are the ones to look at first.

---

### Alternative Crops

Where a crop is losing suitability, Groundshift scores every other crop on the same projected climate and ranks them by how well they are projected to suit that land: each crop's mean suitability over the loss zone's cells, 0 to 1, for each scenario and period. The crop itself is shown on the same cells for comparison.

Crops are scored in different ways (some on their cited climate limits, some on FAO GAEZ v4 crop cycles, some as GAEZ v4 perennials), and those scores are not on the same scale. Compare crops scored the same way first, and treat a ranking across methods as a first guide.

This is a starting point, not a prescription. Soil conditions, markets, skills, seed and cultural context all matter. What the ranking tells you is: *where crop X is projected to lose, these crops are projected to suit the climate best.*

---

### What to Ask Your Technical Partner

If your organization is using Groundshift, here are useful questions to ask when you receive results:

- **"What is the current suitability score in our main production zones?"** — This gives you the baseline to track over time.
- **"Are any of our calibration anchors below threshold or trending downward?"** — This is the early warning system.
- **"How many cells are projected to become loss zones by 2040 under ssp245?"** — This gives you the urgency framing for medium-term planning.
- **"What is the confidence tier on the opportunity zones?"** — Low-confidence zones need ground verification before investment decisions.
- **"For our loss zones, which other crops are projected to suit them, and how was each scored?"** — This opens the conversation about viable alternatives, with each crop's method in view.

---

### Telling Groundshift What You See

Nobody has yet checked Groundshift's satellite rules against what happens on farms. You can. A field observation records something your organisation has seen, such as coffee failing or land greening, with:
- an area at least 0.1° (about 11 km) on each side;
- the years it happened over;
- how you know it: a field visit, a farmer survey, extension records or a published study;
- where the record comes from.

- **No farm and no person can be found from a record.** A record has no field for a name or a farm's location, and a smaller area is refused.
- **Records are shared under CC BY 4.0 by default,** so anyone may use them if they credit you. You may choose another licence. A file that may not be shared stays on your partner's computer and is never published.
- **When the records are read against the zones,** the report will say where they agree and where they don't ("2 observations agree, 1 disagrees"). They will not lower a zone's confidence: how reliable each kind of record is, is not known yet either. The satellite rules are already checked against them; the zones are not yet.

Your technical partner copies `field_observations/TEMPLATE.yaml`, fills it in with you, and checks it (Part 2, "Field observations").

---

## Part 2 — For Field Agronomists and NGO Staff

### Prerequisites

- Python 3.12 or later
- Git
- At minimum 5 GB of free disk space for climate data
- An internet connection for the first data download

```bash
git clone https://github.com/mtgiguere/groundshift.git
cd groundshift
pip install -e ".[dev]"
```

---

### Step 1 — Download Climate Data

You need at least **WorldClim** data to run the Describe phase. Wheat, maize and cacao also need the GAEZ v4 tables (below). Everything else is optional and adds outputs.

```bash
# WorldClim v2.1 — 1970–2000 climate normals, elevation, vapour pressure, solar radiation
# and wind (for Penman-Monteith evaporation and the relative humidity cacao is limited by)
# (~200 MB download, free, no account required; re-running fetches only what is missing)
python scripts/ingest/download_worldclim.py

# The default baseline period, 1981–2000 (FAO GAEZ v5's historical period),
# averaged from WorldClim's historical monthly weather (~1.2 GB download, ~75 MB kept)
python scripts/ingest/download_worldclim_historical.py --period 1981-2000
```

Optional additions:

```bash
# ERA5 reanalysis — recent (2015–2024 by default), annual means only, so it serves olive alone today
# Requires a free CDS API key: https://cds.climate.copernicus.eu/how-to-api
pip install -e ".[ingest]"
python scripts/ingest/download_era5.py

# Sentinel-2 NDVI composite — satellite ground-truth signal (free, no account)
# Ethiopia 2023: 15,077 scenes in 28 minutes, a 74 KB file (December 2026)
python scripts/ingest/download_sentinel2.py --region ethiopia --year 2023

# Landsat historical trend — per-pixel NDVI slope since 1985 (free, no account)
# Ethiopia 1985-2023: 67,922 scenes in about two hours, 131 MB kept in data/landsat/years,
# so a stopped run resumes (December 2026). TM, ETM+ and OLI are put on one scale before
# the trend: --harmonize region (default) fits the lines on the region's own overlap,
# roy2016 uses Roy et al. (2016), none leaves them as delivered
python scripts/ingest/download_landsat.py --region ethiopia

# CMIP6 climate projections — required for Predict and Prescribe phases
python scripts/ingest/download_worldclim_future.py
# Choose other climate models with --gcm MODEL [MODEL ...] (see worldclim.org/data/cmip6)

# FAO GAEZ v5 crop suitability — optional benchmark for the Describe phase (free, no account)
python scripts/ingest/download_gaez.py

# GAEZ v4 agro-climatic constraint tables (FAO & IIASA 2021, Appendix 5-1) — required for wheat, maize, cacao and coffee; CC BY-NC 4.0: non-commercial use only
python scripts/ingest/download_gaez_tables.py

# Where crops are grown (Monfreda et al. 2008) — calibration anchors are judged on the crop's own cells
python scripts/ingest/download_monfreda.py

# Land tenure context for Prescribe (Prindex 2023-2024 survey) — free, CC BY-NC 4.0: non-commercial use only
python scripts/ingest/download_land_tenure.py
```

No plugin changes a score today: the frost, drought, heat, phenology, coffee leaf rust, groundwater and cooperative access plugins were retired in December 2026 (docs/PLUGIN.md, "Retired plugins", says why and what a sound version needs). Every run says so with `plugins: none`; when a plugin does run, that line names it and its data.

---

### Step 2 — Run the Describe Phase

The Describe phase answers: **what is the current situation?**

```bash
groundshift run --crop coffee --region ethiopia --phase describe
```

To keep a report, redirect it to a file: `groundshift run ... > report.txt`. On Windows the file is written in the console's code page, and letters it lacks (the ğ in Karacadağ) are written as `?`. Run with `python -X utf8 -m groundshift run ...` to keep every letter.

"Current" climate is the 1981–2000 average by default, the historical period FAO's GAEZ v5 uses. Choose another period with `--baseline START-END`, anywhere within 1960–2021. `1970-2000` uses WorldClim's published normals; any other period must first be built with `download_worldclim_historical.py --period START-END`. The `baseline:` line always names the period used.

```bash
groundshift run --crop coffee --region ethiopia --phase describe --baseline 2001-2020
```

Add `--source era5` to use ERA5 reanalysis (2015–2024 by default) instead of WorldClim. ERA5 carries annual temperature, rainfall and altitude only, so it serves profiles that score just those (such as olive); every other crop needs a WorldClim or manifest baseline:

```bash
groundshift run --crop olive --region ethiopia --phase describe --source era5
```

Add `--imagery sentinel2` to compare the climate suitability score against actual satellite-observed NDVI:

```bash
groundshift run --crop coffee --region ethiopia --phase describe --imagery sentinel2
```

Add `--imagery landsat` to include the historical NDVI trend (per-pixel OLS slope since 1985):

```bash
groundshift run --crop coffee --region ethiopia --phase describe --imagery landsat
```

Combine both imagery sources in one run:

```bash
groundshift run --crop coffee --region ethiopia --phase describe --imagery sentinel2 landsat
```

Add `--gaez` to compare the suitability score with FAO's own model, GAEZ v5:

```bash
groundshift run --crop coffee --region ethiopia --phase describe --gaez
```

This prints a header and one line for each of two GAEZ v5 layers, its suitability index (soil and terrain included) and its climate-only layer (fc0): the Pearson correlation `r` between the two surfaces, the mean difference, and the mean absolute difference (difference = Groundshift − GAEZ, so positive means Groundshift is more optimistic). Read it this way:

- **r is the main agreement measure.** The two indices measure different things: Groundshift scores climate-envelope fit, GAEZ scores the share of attainable yield. Their levels need not match, but where good and poor places are should.
- **The comparison uses GAEZ's 1981–2000 baseline at low input, rain-fed**, the closest GAEZ setting to smallholder farming. GAEZ v5 publishes low-input results for the historical baseline only. Groundshift's default baseline is the same period, so both describe the same years; with another `--baseline`, part of any difference is the change in climate between the periods.
- **For coffee, read the climate-only line.** GAEZ v5's coffee suitability index is the better of arabica and robusta in each cell; its climate-only layer, like Groundshift's profile, is arabica. In hot lowlands where only robusta does well, the index is the more optimistic: in Colombia and Central America it even runs against GAEZ's own arabica layer (r −0.29 in both, December 2026).
- **`r=n/a`** means the correlation is undefined, usually because one surface is the same everywhere (e.g. GAEZ rates the whole region unsuitable for olive).
- Crops GAEZ v5 does not model (wine grape) print "GAEZ v5 has no layer for this crop".

**Interpreting Describe output** (a coffee run, December 25, 2026; the last two lines appear with `--imagery sentinel2` and `--imagery landsat`):

```
Groundshift — Describe phase
  crop:    coffee
  region:  ethiopia
  baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); variables computed with WorldClim's bioclim definitions; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
  arabica coffee: GAEZ v4 arabica coffee (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial scored over the year, on heat units above 0 °C (5500-8000 best) and on its days in each 5 °C class of the year, and on relative humidity: the annual mean and the lowest monthly mean, by GAEZ's Type A function; not in the subtropics, not in the temperate, not in the boreal, not in the arctic; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), (min(LGP, 270) - 60) / 180, at most 1; wetness and frost: GAEZ v4 agro-climatic constraints, Coffee arabica
  water balance: GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.5) against the reference crop's need, Kc x ET0; its growing period, days above 5 °C with ETa at least 0.4 of ETm, sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, 1 = no loss to a short growing period
  agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (GAEZ's LGP from the reference water balance, and its equivalent from annual rainfall over ET0), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
  caveats:
    - dry season: not scored (judged only through GAEZ v4's published rule, the growing period's harvest-index adjustment (Table 4-1), which marks down a dry season that is too long. Arabica's need for a short dry spell to flower is not scored: Sys, van Ranst, Debaveye & Beernaert (1993), as tabled in Grüter et al. (2022), PLoS ONE 17(1):e0261976, Table 1, rate 1-4 months with rainfall under half of PET best, 0 and 5 moderately suitable, 6 marginal and more not suitable. GAEZ has no such rule. Scored beside its growing period, the long side judged the same dryness twice: Ethiopia's mean score halved (0.16 to 0.09, December 2026).)
    - arabica coffee: daily temperatures are interpolated from monthly means, as GAEZ reads its temperature profiles, so cold snaps and heat waves are not seen; relative humidity is the same for every period (its source is named with the climate data), so a change in humidity, past or projected, is not seen
    - water balance: rain is the month's total spread evenly over its days, which lengthens the growing period where rain falls in storms; the soil holds a reference 100 mm, as GAEZ's reference balance does, whatever the real soil holds; GAEZ's matching leaf-area adjustment (Table 4-1) acts through its biomass model and is not applied
    - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; the growing period is counted on rain spread evenly over each month, which lengthens it where rain falls in storms; yield lost to rainfall varying from year to year (GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it
    - ET0: solar radiation, wind and relative humidity are held at 1970-2000 normals for every period, with each period's own temperatures, so a change in sunshine, wind or humidity, past or projected, is not seen; WorldClim does not publish its wind's measurement height, read as 10 m (climate_variables.yaml)
  plugins: none
  cells:   6015 scored, 1710 viable (score > 0)
  score:   min=0.000  mean=0.163  max=0.823
  divergence (climate - observed):  min=-0.888  mean=-0.468  max=0.386
  trend (NDVI/year):  mean=+0.0005  declining=1886  improving=4129 of the region's scored cells
```

- **viable cells** — cells where the climate envelope allows a score above zero. Use this for region sizing.
- **score mean** — average over all cells including zeros; typically low for heterogeneous regions.
- **divergence** — the crop's suitability score minus the satellite NDVI rescaled to 0–1, (NDVI + 1) / 2. The two measure different things, the crop's climate against all vegetation, so the level runs negative: over Ethiopia the median is between −0.38 (maize) and −0.60 (cacao) for every crop, because a cell can be green whether or not it suits the crop. Read where it departs from that level, not its sign. It is mapped, not counted in zone confidence.
- **trend** — the mean slope of yearly Landsat NDVI, and how many of the region's scored cells are greening and browning, after TM, ETM+ and OLI were put on one scale (the download's `--harmonize`). Without that, OLI's higher readings from 2013 on show as greening: over Ethiopia the median slope was +0.0013 a year as delivered, +0.0004 once the sensors were matched on the region's own overlap.

**Calibration anchors**, here for maize in Ethiopia, where the crop map has state-level census:

```
  calibration anchors:
    cells: where the crop is grown, from Monfreda et al. (2008) harvested area, circa 2000 (census 1997-2003), irrigated and rain-fed together; the whole box where its census cannot place the crop
    [origin_center] Iowa — US Corn Belt: n/a (outside region)  (expected >= 0.70)
    [production_reference] Ethiopia — Jimma / Wolega Highlands: 0.966  (expected >= 0.60)
      weighted by 173.2 thousand ha of maize (census mostly state or province)
    [stress_reference] Brazil — Nordeste Semi-Arid: n/a (outside region)  (stress reference — no floor)
```

Weighted by where maize is actually harvested, Jimma scores 0.97; its whole box scores 0.94. The weighting matters most where a box takes in land the crop is not grown on: before maize's December 2026 revision, the whole box scored 0.54 and would have alerted, while the cells that grow maize scored 0.89. Without the crop map (`python scripts/ingest/download_monfreda.py`), the `cells:` line says anchors were judged on the whole box.

- `n/a (outside region)` — the anchor is not within the requested analysis region. Run a broader region to score it.
- `*** ALERT ***` — score is below the role-based expected minimum. Record it. Investigate whether it reflects real climate change, data gap, or a modeling issue before raising an alarm to stakeholders.

---

### Step 3 — Run the Predict Phase

The Predict phase requires WorldClim's CMIP6 downscaled projections (`download_worldclim_future.py`). It runs the same climate envelope model against projected climate under SSP2-4.5 and SSP5-8.5 for the 20-year periods 2021–2040, 2041–2060 and 2081–2100. The projections are on the same 10′ grid as the baseline, so current and future compare cell for cell.

```bash
groundshift run --crop coffee --region ethiopia --phase predict
```

Predict scores the projections alone, so it refuses the options that choose or check today's climate (`--source era5`, `--baseline`, `--imagery`, `--gaez`) rather than run without them. Describe likewise refuses `--gcm`, and Prescribe refuses `--gaez` and `--source era5`: the CMIP6 projections are downscaled to WorldClim, so an ERA5 baseline would count the two datasets' differences as climate change.

By default the climate is the mean of five CMIP6 models: four of the five FAO GAEZ v5 uses, with MIROC6 in place of GFDL-ESM4, which WorldClim does not publish in full. To use your own choice, name the models (any WorldClim publishes):

```bash
groundshift run --crop coffee --region ethiopia --phase predict --gcm MRI-ESM2-0 MIROC6
```

Output (real run, December 24, 2026; see the note on viable cells in Part 1):

```
climate: WorldClim 2.1 CMIP6 downscaled projections, mean of 5 models: IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; altitude from WorldClim 2.1 elevation (10m); relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them

[ssp245 / 2021-2040]  min=0.000  mean=0.151  max=0.815  viable=1613 cells
[ssp245 / 2041-2060]  min=0.000  mean=0.138  max=0.813  viable=1526 cells
[ssp245 / 2081-2100]  min=0.000  mean=0.113  max=0.808  viable=1353 cells
[ssp585 / 2021-2040]  min=0.000  mean=0.151  max=0.816  viable=1601 cells
[ssp585 / 2041-2060]  min=0.000  mean=0.127  max=0.810  viable=1445 cells
[ssp585 / 2081-2100]  min=0.000  mean=0.064  max=0.800  viable=872 cells
```

The `climate:` line is part of the result. Keep it with any number you quote: a projection from one hand-picked model can look very different from the default.

The gap between ssp245 and ssp585 at each horizon reflects projected divergence under different emissions trajectories. Use this to frame the cost of inaction in terms stakeholders can respond to — not abstract temperature numbers, but viable area for their specific crop.

---

### Step 4 — Run the Prescribe Phase

The Prescribe phase requires the WorldClim baseline and the WorldClim CMIP6 projections, and accepts the same `--gcm` choice as Predict, and Describe's `--baseline` and `--imagery`. It computes change from current conditions, detects opportunity and loss zones, and ranks the other crops where the crop is losing. Scoring the other crops takes most of the run: about 6 minutes for coffee in Ethiopia (December 24, 2026), with "Scoring 6 other crops..." shown on stderr meanwhile.

```bash
groundshift run --crop coffee --region ethiopia --phase prescribe
```

**Delta surface output:**

```
[ssp245 / 2021-2040]  gaining= 413  losing=1365  mean_delta=-0.015
[ssp585 / 2081-2100]  gaining= 169  losing=1685  mean_delta=-0.103
```

- **gaining** — cells improving in suitability relative to current baseline
- **losing** — cells declining
- **mean_delta** — average signed change across all cells. Negative means the region is overall declining.

**Opportunity zones:**

```
opportunity zones (emerging — currently low suitability, meaningfully gaining):
[ssp245 / 2021-2040]    86 cells  confidence=low
```

These are cells below 0.3 now and gaining more than 0.1 under projections (cut-offs Groundshift chose; no source sets them, and every run prints them). `confidence=low` means the signal comes from the projections only: without `--imagery landsat`, Prescribe has no satellite data to check the zones against, so every zone is low. With it (the region's file downloaded first), a zone is medium where the Landsat NDVI in its own cells has a greening trend unlikely to be chance (by default; the rule is a choice, below), and the report names the file. Satellite-verify on the ground before making investment recommendations based on low-confidence zones.

**Loss zones:**

```
loss zones (currently viable, meaningfully declining):
[ssp585 / 2081-2100]  1173 cells  confidence=low
```

Cells at 0.3 or more now and losing more than 0.1. These are the priority for early transition support conversations with farmers. A loss zone is medium where the Landsat NDVI in its own cells has a browning trend unlikely to be chance (`--imagery landsat`, by default): the projections and the vegetation seen since 1985 agree.

With `--imagery sentinel2 landsat` (December 25, 2026), every coffee zone in Ethiopia stays low, because the vegetation has moved against the projections: the opportunity zones' cells browned (median −0.0005 NDVI a year; 29–34% of cells greening) and the loss zones' cells greened (median +0.0003 to +0.0008; 61–75% greening). That does not refute the projections, which are about the climate to come, and green cover is not coffee; it means the satellite record does not yet support them.

**Choosing the trend rule.** What "agrees" means is a choice, `--trend-rule`, and the report names the one used. No source sets one for this use, and which reads the ground best is for observations from the ground to say:
- `sign`: the median of the per-cell trends over the zone's cells points the zone's way. Where there is no trend at all it agrees about half the time.
- `size`: that median is also larger than the floor, how far the choice of sensor correction moves it (the region's own fit against Roy et al.'s line).
- `significance` (the default): the zone's yearly NDVI has a Mann-Kendall trend its way at `--trend-alpha` (0.05 by default), corrected for years that follow each other.
- `both`: size and significance.

Size and significance read each year's NDVI, which `download_landsat.py` keeps beside the trend (`landsat_ndvi_years_{region}.tif`). A trend downloaded before December 26, 2026 has no such file: running the download again makes both from the kept scenes (46 s for Ethiopia). Under the default, prescribe refuses such a download and says how to make the file. Each zone's line shows what its cells showed:

```bash
groundshift run --crop coffee --region ethiopia --phase prescribe --imagery landsat
```

```
  imagery: landsat_ndvi_trend_ethiopia.tif (zone confidence counts the Landsat trend in each zone's cells by the significance rule, alpha 0.05; the Sentinel-2 divergence is mapped by describe, not counted)
  ...
  opportunity zones (emerging — currently low suitability, meaningfully gaining):
  [ssp245 / 2021-2040]    86 cells  confidence=low  trend -0.0005 NDVI/yr, floor 0.0009, p=0.51
  ...
  loss zones (currently viable, meaningfully declining):
  [ssp245 / 2021-2040]   262 cells  confidence=low  trend +0.0007 NDVI/yr, floor 0.0009, p=0.23
```

(December 31, 2026, 4.3 minutes, under the default rule.) The trend is the zone's median, in NDVI a year. The floor is printed whenever the download kept both corrections, and p whenever it kept the years. A p near 0 would mean a trend unlikely to be chance; here the loss zone's greening has p = 0.23, and every coffee zone stays low under every rule. `python -m scripts.check_trend_rules --crop coffee --region ethiopia` measures what each rule costs, how often it agrees on shuffled years and whether its answer holds under each sensor correction (docs/ARCHITECTURE.md, Phase 3).

**Alternative crops:**

```
alternatives where Coffee (Arabica) is losing (each crop's mean projected suitability over the zone's cells, 0-1):
                                ssp245     ssp245     ssp245     ssp585     ssp585     ssp585
                             2021-2040  2041-2060  2081-2100  2021-2040  2041-2060  2081-2100
  loss zone cells                  262        455        763        265        584       1173
  Coffee (Arabica) itself         0.28       0.28       0.25       0.26       0.26       0.16  GAEZ v4 perennial
  1. Maize                        0.75       0.77       0.77       0.77       0.78       0.76  GAEZ v4 crop cycles
  2. Wheat                        0.56       0.52       0.46       0.53       0.49       0.31  GAEZ v4 crop cycles
  3. Cacao                        0.26       0.32       0.34       0.29       0.33       0.32  GAEZ v4 perennial
  4. Tea                          0.14       0.19       0.22       0.15       0.21       0.22  climate limits
  5. Wine Grape                   0.17       0.10       0.07       0.15       0.08       0.01  climate limits
  6. Olive                        0.15       0.08       0.03       0.15       0.06       0.00  climate limits
  ranked by the average of the columns; — marks a projection with no loss zone, n/a a crop with no score in the zone
  scored different ways (GAEZ v4 perennial, GAEZ v4 crop cycles, climate limits): all run 0-1 but are not the same scale, so compare crops scored the same way first
```

Each column is one scenario and period's loss zone, and each value a crop's mean projected suitability over that zone's cells. The crops are scored on the same projections as coffee, under the same water regime and input level. In the coffee run above, maize is projected to suit coffee's loss zones best in every column (0.75–0.78), against coffee's own 0.16–0.28 there. Wheat suits them less as the century goes on, down to 0.31 by 2081–2100 under ssp585. Cacao, the one crop scored the same way as coffee, scores 0.26–0.34, a little above coffee itself. For wheat in Ethiopia (December 23, 2026; 13 minutes, most of it wheat's own seasons), maize scores 0.70–0.74 in wheat's loss zones against wheat's own 0.28–0.42 there. Both are scored on GAEZ v4 crop cycles, so that comparison is like with like.

- **The rank** is the average of a crop's columns. A projection with no loss zone shows `—` and is left out.
- **A crop with no score for some of a zone's cells** has those cells left out of its mean, and the value is marked `*`.
- **A crop whose data is missing** is listed as `not scored`, with the reason and how to get the data, and the rest are still ranked. For example, cacao, coffee, maize and wheat need GAEZ's tables from `python scripts/ingest/download_gaez_tables.py`.
- **Method**, at the end of each row: tea, wine grape and olive are scored on their cited climate limits, wheat and maize on GAEZ v4 crop cycles, and cacao and coffee as GAEZ v4 perennials. These scales differ, so compare crops of the same method first.

Soil type, market access, seed and farmer skills all need their own assessment. The API's `/transitions` has no region or climate to score crops on, so it ranks them by how far their climate limits overlap instead.

**Context (not scored):**

```
context (not scored):
  land tenure: adults who think it likely they could lose the right to use their home or other property against their will in the next five years (Prindex round two (2023-2024), CC BY-NC 4.0; national, not farmland only)
    Ethiopia: 21% (914 adults surveyed)
```

Whether a farmer can act on a recommendation depends on more than climate. Prescribe ends with context for the countries the region is named for (Central America lists its seven countries; Belize was not surveyed). Land tenure is the share of adults who think it likely they could lose the right to use their home or other property against their will in the next five years, from Prindex's 2023–2024 survey (914 adults in Ethiopia, 953 in Colombia, 945 to 979 in each Central American country), so a figure can be a few points off either way. It is national and covers all property, not farmland only, so treat it as a reason to ask about tenure locally, not as a measure of any one place. It is never multiplied into a score. Without the data (`python scripts/ingest/download_land_tenure.py`) the line says so. Prindex data is CC BY-NC 4.0: non-commercial use only.

---

### Using the results in QGIS or ArcGIS Pro

Any phase can also write its results as files a GIS opens directly, so you can work with them in the tools you already use. Add `--out` and a new (or empty) folder:

```bash
groundshift run --crop coffee --region ethiopia --phase prescribe --out outputs/coffee_ethiopia
```

The report prints as usual and ends with `files:   outputs/coffee_ethiopia (run.json lists each layer)`. The folder holds:

| Phase | Files |
|-------|-------|
| describe | `suitability.tif`; `divergence.tif` with `--imagery sentinel2`; `ndvi_trend.tif` with `--imagery landsat`; `anchors.gpkg`, the calibration anchors' boxes with their scores |
| predict | `suitability_<scenario>_<period>.tif` for each projection, e.g. `suitability_ssp245_2021-2040.tif` |
| prescribe | `suitability_baseline.tif`, and for each projection `change_…tif` (−1 to +1), `opportunity_…tif` and `loss_…tif` |
| all | `run.json` (every layer, what it is, and the run's provenance) and `report.txt` (the report exactly as printed) |

Grids are GeoTIFF, on the climate data's own longitude/latitude grid (EPSG:4326; WorldClim's cells are 10′, about 18 km); anchors are a GeoPackage. Cells with no score (sea, or outside the data) are blank. In the opportunity and loss layers 1 means the cell is in the zone, 0 that it is not, and blank that there is no data: Groundshift does not know, which is not the same as "not a zone". Each layer's name says its rule, e.g. "1 = suitability now below 0.3 and rising by more than 0.1".

Open them as you would any raster or vector file: drag them into QGIS, or use Add Data in ArcGIS Pro. Each layer carries the run's provenance in its metadata (in QGIS: Layer Properties → Information): the crop, region and phase, the climate data and models (`data_1`, `data_2`), the water regime, every caveat (`caveat_1`, …), season definitions where the crop has them, and the plugins (`none` today). A layer copied out of the folder still says what it rests on. The files were checked by opening a real run in QGIS 3.20; ArcGIS Pro reads GeoTIFF and GeoPackage, but they have not yet been tested in it.

The folder must be new or empty, so one run's files are never mixed with another's; nothing is written if the run fails. The files carry the same licences as the data behind them; prescribe's `run.json` includes the Prindex land tenure figures, which are CC BY-NC 4.0 (non-commercial use only).

### The QGIS plugin

The plugin runs Groundshift from inside QGIS and loads the results as styled layers, so you never need the command line. It does no analysis itself: it starts Groundshift as its own program, with its own Python, so nothing has to be installed into QGIS.

**Install it**

1. Install Groundshift and its data (Prerequisites and Step 1 above), and check `groundshift list` works.
2. Build the plugin: `python -m scripts.build_qgis_plugin` writes `dist/groundshift_qgis-0.1.0.zip`.
3. In QGIS: **Plugins → Manage and Install Plugins → Install from ZIP**, choose the zip, then **Install Plugin**.
4. Open it from **Plugins → Groundshift** or its toolbar button.

**First run**

Set **Groundshift program** to `groundshift.exe` (on Windows, in your Python's `Scripts` folder; `where groundshift` finds it), or to the `python.exe` Groundshift is installed in. The plugin then asks Groundshift for its crops and regions, so the lists always match your copy. Choose a **results folder**: each run writes to a new folder inside it, named for the crop, region, phase and time.

**A run**

Choose the crop, region, phase and water regime, and for a rain-fed run how rain is judged ("Rainfall judged by": the crop's own way by default; see [How a rain-fed run judges rain](#how-a-rain-fed-run-judges-rain)). Optionally, set a baseline period (blank: 1981–2000) and the climate models for predict and prescribe (the five-model default is filled in). Then press **Run**. The report appears as Groundshift prints it, and **Cancel** stops the run. When it finishes, the layers load in one group named for the run, and the map zooms to the region.

Only the run's main layer starts switched on: the first change layer for prescribe, otherwise the first suitability layer, plus the calibration anchors. The rest load switched off, because grids stacked on each other hide each other. Tick them in the **Layers** panel to see them. Each layer's key is under its name in the Layers panel (expand it with the arrow), and says in numbers what each colour means.

| Layer | Drawn as |
|-------|----------|
| suitability | faint grey at 0 (unsuitable), then light blue just above 0 to dark blue at 1 (optimal) |
| change | red (less suitable) to faint grey (no change) to blue (more suitable), on one scale for every projection in the run so they compare |
| opportunity / loss zones | blue / red where the cell is in the zone, faint grey where it is not, blank where there is no data |
| calibration anchors | outlines, labelled with name and score on a white halo; red and labelled ALERT when an alert fires |

Grids are drawn at 75% opacity, and "nothing here" (unsuitable, no change, not a zone) is a faint grey, so a basemap's borders and place names show through. A change layer's scale runs to the 2nd and 98th percentiles of the run's change values (QGIS's default range for its cumulative count cut), so a few extreme cells cannot wash every other cell out to grey. Cells beyond the scale take its end colour, and the key says "or more". For a cell's exact value, use QGIS's **Identify Features** tool. All of this is only a starting point: change any of it in **Layer Properties → Symbology** and **Transparency**.

The colours were chosen to stay distinguishable for colour-blind readers, and an alert never relies on colour alone. Every layer's **Layer Properties → Metadata** gives what it is and the run's provenance (data, models, water regime, caveats, plugins, and land tenure for prescribe); **Information** shows the same lines from the file itself.

Tested on QGIS 3.20 on Windows, against real Groundshift runs. QGIS 4, macOS and Linux have not been tested yet. Imagery (`--imagery`), ERA5 and the GAEZ comparison are command-line only for now.

---

### Using Your Own Climate Data

An organisation with better local data, such as a national meteorological service's gridded climate, can use it as the baseline. Put the 36 monthly GeoTIFFs (minimum and maximum temperature, and precipitation, one file per month) in a folder with a manifest:

```yaml
dataset: Example national gridded climate v2
period: 1991-2020
citation: Example Met Agency (2024), doi:...
files:                      # relative to this file; {month} is 01..12
  tmin: tmin_{month}.tif
  tmax: tmax_{month}.tif
  prec: prec_{month}.tif
units:
  temperature: degC         # or K
  precipitation: mm/month   # or mm/day
```

```bash
python -m groundshift.cli run --crop coffee --region ethiopia --phase describe \
  --baseline path/to/manifest.yaml
```

Every field is required; the dataset, period and citation are printed with every result. The files may be on any grid and in any coordinate system (each needs one). They are averaged onto WorldClim's 10′ grid, so altitude, the CMIP6 projections, the GAEZ comparison and the calibration anchors line up cell for cell. Detail finer than 10′ (about 18 km) is averaged away for now. Cells the data does not cover are left out. After unit conversion the values are checked: Kelvin labelled as °C, minimum and maximum temperature swapped, or negative rainfall stop the run with the reason.

### Rain-fed or irrigated

Runs are rain-fed by default: they score everything the profile has, rainfall included. A farm that irrigates is asking a different question, so it gets its own run:

```bash
python -m groundshift run --crop wheat --region ethiopia --phase describe --water irrigated
```

```
  water:   irrigated (rainfall not scored; water supply not assessed); a long wet season judged by GAEZ v4's agro-climatic constraints for irrigated land at low inputs
  caveats:
    - water supply: not scored (irrigated run: rainfall is not scored (annual_precipitation_mm, the crop water balance); the score assumes irrigation water keeps coming. ...)
  plugins: none
  cells:   6015 scored, 2784 viable (score > 0)
  score:   min=0.000  mean=0.401  max=1.000
```

An irrigated run still scores heat and frost, which irrigation does not fix. For a crop with agro-climatic constraints (wheat, maize, cacao, coffee), it also still judges a long wet season, whose pests, diseases and wet fields irrigation does not remove, as the `water:` line above says. It does not tell you whether the water will keep coming: rivers, snowmelt and groundwater change in other ways than rain, and partly for reasons that are not climate (pumping, allocation). Calibration anchors are judged only in runs of their own regime. `--gaez` is refused with `--water irrigated`, because the GAEZ layer it compares with is rain-fed.

### How a rain-fed run judges rain

Rain matters when it falls while the crop grows. Annual rainfall cannot tell: Henan, on the North China Plain, gets 650 mm a year, enough by FAO Ecocrop's annual limits for wheat, but most of it falls in the July–August monsoon, between the wheat harvest in June and sowing in October. Wheat and maize are therefore judged by GAEZ v4's crop water balance (their profile's `water_balance`): day by day through each season, the rain and the water stored in the soil against the crop's need, and the yield lost to the shortfall in each crop stage. Too much rain, which brings pests, diseases and waterlogging, is judged by GAEZ v4's agro-climatic constraints (below):

```bash
python -m groundshift run --crop wheat --region ethiopia --phase describe
```

```
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by GAEZ v4's crop water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
  ...
  water balance: GAEZ v4 crop water balance (FAO & IIASA 2021, Ch. 3-4; Table A4-2.1): each season's daily rain, snowmelt and soil water (100 mm held; depletion fraction 0.55, FAO-56 Table 22) against its crop type's need, Kc x ET0, scored by GAEZ's water-stress factor fc2; rain-fed relative yield, 1 = no loss to drought
  caveats:
    ...
    - water balance: rain is the month's total spread evenly over its days: ...
  cells:   6015 scored, 2617 viable (score > 0)
  score:   min=0.000  mean=0.283  max=1.000
```

`--rainfall annual` judges by the profile's rainfall limits instead (for wheat, Ecocrop's annual rainfall), as every crop without a water balance is judged:

```
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the profile's rainfall limits (--rainfall annual)
  cells:   6015 scored, 2214 viable (score > 0)
  score:   min=0.000  mean=0.215  max=1.000
```

The balance keeps the soil at a reference 100 mm, as GAEZ's reference balance does; a profile can set another value. What it measures, where it departs from GAEZ, and how its results compare with GAEZ v5 are in [ARCHITECTURE.md](ARCHITECTURE.md). The QGIS plugin offers the same choice ("Rainfall judged by").

Wheat, maize and cacao judge too much rain the way GAEZ does, by its agro-climatic constraints: the yield lost to pests, diseases and weeds, to damaged grain and to fields too wet to work grows as the wet season lengthens, and early and late frost cost yield too. The losses are GAEZ v4's own tables, which are licensed for non-commercial use only, so they are downloaded rather than shipped (`python scripts/ingest/download_gaez_tables.py`, above); a wheat, maize or cacao run without them stops and says so.

```bash
python -m groundshift run --crop maize --region ethiopia --phase describe
```

```
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by GAEZ v4's crop water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
  ...
  agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), low inputs, rain-fed: yield lost to pests, diseases and weeds, to damaged yield formation and to wet fields and produce as the moist growing period lengthens (...), and to early and late frost (days above 10 °C), for each crop type and cycle; factor fc3, 1 = no loss
  caveats:
    ...
    - agro-climatic constraints: GAEZ's loss ratings are expert judgements, not measured here; ...
  cells:   6015 scored, 4500 viable (score > 0)
  score:   min=0.000  mean=0.406  max=1.000
```

The losses depend on how the crop is farmed. GAEZ rates three input levels: low (traditional varieties, no fertilizer or pesticides, hand labour), intermediate and high (improved varieties, fertilizer, pest control, machinery). Runs use low by default, as most smallholders farm and as the GAEZ v5 layer `--gaez` compares with; `--inputs intermediate` or `--inputs high` picks another, and the `water:` line names it. In Ethiopia, high inputs raise maize's mean from 0.406 to 0.445. The input level changes only these losses, so it is refused for crops without them and with `--rainfall annual`. The QGIS plugin has the same choice ("Input level").

Cacao is a tree crop, scored over the whole year as GAEZ scores its perennials: warmth, no cold days, and relative humidity, which GAEZ limits for cocoa (the air must be neither too dry in the driest month nor too damp all year). Humidity is read from WorldClim's vapour pressure, which WorldClim publishes for 1970–2000 only, so every period, today's and the projections', is scored on that humidity, and the output says so. Rain-fed, a growing period shorter than 270 days lowers the yield, by GAEZ's rule for perennials.

```bash
python -m groundshift run --crop cacao --region colombia --phase describe --gaez
```

```
  baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 1981-2000 average (10m); ...; relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. 1998), held for every period: WorldClim's historical weather and projections carry no humidity; ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43), each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25), with solar radiation, wind (read as measured at 10 m, converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from WorldClim 2.1 1970-2000 normals (10m), held for every period with each period's own temperatures: WorldClim's historical weather and projections carry none of them
  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall judged by the growing period of GAEZ v4's reference water balance, too much of it by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual for the profile's rainfall limits)
  ...
  cells:   6094 scored, 5238 viable (score > 0)
  score:   min=0.000  mean=0.540  max=1.000
  GAEZ v5 (1981–2000, low input, rain-fed; diff = Groundshift - GAEZ):
    ...
    climate only, agro-climatic constraints (fc0):  r=0.754  mean diff=+0.142  mean |diff|=0.164  (6094 cells)
```

Groundshift rates cocoa higher than GAEZ v5 does, for reasons measured and written down in [ARCHITECTURE.md](ARCHITECTURE.md): GAEZ v5 cuts cocoa for a long dry season by a rule it has not published, and our wet season's losses come out smaller than GAEZ v5's.

### Caveats

Every result lists what might not be true about it, under `caveats:`:

```
  caveats:
    - altitude_m: no cited source for these limits (unrevised profile: ...)
    - frost: not scored (trees are killed near -10 °C ..., but monthly mean minimums cannot show single cold nights.)
```

- **no cited source** — nobody has recorded where these limits came from. They are still scored; treat the result as a rough guide until the profile is revised.
- **not scored** — the crop has this limit, but the profile cannot score it, usually because no reliable number has been published. The score does not account for it.
- **reaches beyond what is found on land** — a value no place on Earth has; probably a typo in the profile.
- **method notes** — known weaknesses of how something is calculated, such as evaporation (ET0) whose radiation, wind and humidity are held at 1970–2000 values.

`caveats: none` means every limit is cited and scored. Groundshift refuses to run at all with a profile whose numbers can't be true (thresholds out of order, impossible counts, Fahrenheit, or a threshold that doesn't say where it came from).

### Calculator Settings

Variables that are not published ready-made, such as the number of dry months, are calculated from monthly climate. How they are calculated is set once for every crop in a run, in `climate_variables.yaml` at the repository root, and printed with every output that uses them (no shipped profile has scored dry months since coffee became GAEZ's arabica, December 2026; the setting stays for profiles that do):

```yaml
et0:
  method: penman_monteith   # FAO-56 Eq. 6; or hargreaves, FAO-56 Eq. 52, temperature only
  wind_height_m: 10         # the height WorldClim's wind was measured at (not published)
dry_months:
  fraction: 0.5             # a month is dry when rainfall < fraction × ET0
```

**Evaporation (ET0).** Reference evapotranspiration is read by dry months, the crop water balances, the growing period and the snow balance, so it is one setting for all of them. The default is FAO-56 Penman-Monteith, which FAO recommends and GAEZ uses. It needs solar radiation, wind and humidity, which WorldClim publishes only as 1970–2000 normals: every period, past or projected, is scored with those normals and its own temperatures. A change in sunshine, wind or humidity is therefore not seen, and every output says so. WorldClim does not say how high its wind was measured; it is read as 10 m, meteorology's standard height (FAO-56), and converted to 2 m by FAO-56 Eq. 47. `method: hargreaves` uses temperature alone; FAO-56 warns it runs high in humid climates and low in windy ones, and its caveat gives the measured difference.

`fraction: 0.5` is the threshold FAO's agro-ecological zoning uses for the growing period (FAO 1996, Soils Bulletin 73). Every setting must be stated; a missing or unknown one stops the run rather than falling back to a default. The bioclim variables (annual temperature and rainfall, warmest month and quarter) are not settings: they reproduce WorldClim's published layers.

**Checking Hargreaves in your region.** FAO-56 asks that the temperature-only Hargreaves equation be checked against Penman-Monteith in each new region. WorldClim has the radiation, wind and vapour pressure Penman-Monteith needs for its 1970–2000 normals only, so the check runs on that period (`download_worldclim.py` fetches them):

```bash
python -m scripts.check_et0 ethiopia colombia --crop coffee
```

For each region it prints median annual ET0 by both methods and how often the dry-month count changes; with `--crop`, each anchor's score (whole box) and the region's mean both ways. Penman-Monteith is computed as a run computes it, wind read at `wind_height_m` (or `--wind-height-m` when the run uses Hargreaves). The figures in the Hargreaves caveat come from this check.

### Available Crops

The following crop profiles are included:

| Crop | File | Calibration anchors |
|---|---|---|
| Coffee (Arabica) | `coffee.yaml` | Yirgacheffe/Sidama (origin), Colombia Huila (production), Central America Pacific (stress) |
| Tea | `tea.yaml` | Darjeeling (origin), Kenya Highlands Kericho (production), Assam Brahmaputra (stress) |
| Cacao | `cacao.yaml` | Côte d'Ivoire Southwest (origin), Ghana Ashanti (production), Central Sulawesi (stress) |
| Maize | `maize.yaml` | Iowa Corn Belt (origin), Ethiopia Jimma/Wolega (production), NE Brazil Nordeste (stress) |
| Olive | `olive.yaml` | Levant: Galilee/Western Syria (origin), Tunisia Sfax (production), Andalucía Interior Jaén (stress) |
| Wheat | `wheat.yaml` | Karacadağ, Southern Anatolia (origin), Punjab, Pakistan/NW India (production, irrigated), Rajasthan (stress) |
| Wine Grape | `wine_grape.yaml` | Bordeaux Médoc/Saint-Émilion (origin), Mendoza Luján de Cuyo/Valle de Uco (production, irrigated), Guadalquivir Lowlands (stress) |

`groundshift list` prints the crops and regions your copy of Groundshift has (`--json` for programs such as the QGIS plugin). To run any crop, use its file stem as the `--crop` argument:

```bash
groundshift run --crop tea --region ethiopia --phase describe
groundshift run --crop cacao --region colombia --phase predict
groundshift run --crop maize --region ethiopia --phase prescribe
```

---

### Available Regions

The currently supported region identifiers are:

```
ethiopia
colombia
central_america
```

These are defined in `groundshift/regions/resolver.py`, and `groundshift list` shows them with the countries each is for. Any other value stops the run with "Unknown region", pointing to that file. If you need a region that is not listed, open an issue on GitHub.

---

### Field observations

Field observations are what people on the ground have seen, for checking the satellite trend rules against and, later, the zones. Each contributing organisation has one file per region: `field_observations/<region>/<your-organisation>.yaml`, copied from `field_observations/TEMPLATE.yaml`, which lists every field and every choice. A file whose licence does not let it be shared goes in `field_observations/local/<region>/` instead. It is read from there, and git ignores it.

```bash
python -m scripts.check_field_observations
```

```
4 records in 1 file:
  ethiopia  groundshift-published-studies.yaml  Groundshift, from published studies  CC-BY-4.0  4 records: greening 3, browning 1
```

That is the repository today (December 31, 2026). Here is the same check on a folder holding only the template, copied unchanged to `ethiopia/your-organisation.yaml`, and then with its box narrowed to 0.05°:

```
1 record in 1 file:
  ethiopia  your-organisation.yaml  Your organisation  CC-BY-4.0  1 record: crop_declining 1
```

```
Refused: field_observations\ethiopia\your-organisation.yaml: record example-record: area: [38.1, 5.9, 38.15, 6.2] is too small to keep a farm from being found; give bbox: [west, south, east, north] in degrees, at least 0.1° a side
```

The format refuses (`core/observations/field_observations.py`):
- **Places too fine to share.** A box smaller than 0.1° a side is refused, and so is a point. Administrative units are not read yet: give a box, and name the district in `place:`.
- **Fields it does not have.** A name, a contact or a farm's location has nowhere to go.
- **Records it cannot place or source.** Every record needs a source and its years. It is refused if the years end after the record was written, if its date is in the future, or if its box lies outside its region.
- **Values off the lists.** The lists cover what was seen, its causes and how it is known. A crop record must name its crop, and `crop_switched` also needs `to:`.
- **A licence that forbids sharing,** outside `local/`. CC0-1.0, PDDL-1.0, CC-BY-4.0, ODC-By-1.0, CC-BY-SA-4.0 and ODbL-1.0 allow it.
- **A file outside a region's folder,** which would otherwise go unread without anyone knowing.

The 0.1° side and the lists are Groundshift's own choices; no source sets them. CI checks every committed file, and checks that the template still passes and lists every choice.

**The trend rules against the records.** `--observations` judges each vegetation record as a zone would be judged: on the Landsat cells whose centres fall in its box, over the record's own years. Two kinds of record are not judged, and the report says why: crop records, which are for the zones, and records with fewer than ten Landsat years in their span (a Groundshift choice).

```bash
python -m scripts.check_trend_rules --observations --region ethiopia
```

```
Field observations against the trend rules, ethiopia: each record's own years,
the trend under the region correction, significance at alpha 0.05.

  groundshift-published-studies: tigray-1975-2006  greening 1975-2006  150 cells, 22 years  trend +0.00169/yr  floor 0.00018  p 0.143
      sign greening, size greening, significance no trend, both no trend
  groundshift-published-studies: tigray-desa-1975-2006  browning 1975-2006  36 cells, 22 years  trend +0.00175/yr  floor 0.00017  p 0.071
      sign greening, size greening, significance no trend, both no trend
  groundshift-published-studies: south-wollo-1997-2009  greening 1997-2009  9 cells, 13 years  trend -0.00643/yr  floor 0.00175  p 0.100
      sign browning, size browning, significance no trend, both no trend
  groundshift-published-studies: hinda-haswa-1997-2010  greening 1997-2010  3 cells, 14 years  trend -0.00152/yr  floor 0.00037  p 0.228
      sign browning, size browning, significance no trend, both no trend

Over 4 records of change and 0 of no change:
  sign         saw 1 of 4 (3 the wrong way, 0 missed); called 0 of 0 unchanged a change
  size         saw 1 of 4 (3 the wrong way, 0 missed); called 0 of 0 unchanged a change
  significance saw 0 of 4 (0 the wrong way, 4 missed); called 0 of 0 unchanged a change
  both         saw 0 of 4 (0 the wrong way, 4 missed); called 0 of 0 unchanged a change
```

(December 31, 2026, 3 seconds.) The four records come from published repeat photography, each with its source (`field_observations/ethiopia/groundshift-published-studies.yaml`). In three of them the satellite disagrees with the photographs:
- Des'a forest was photographed losing trees, but the median NDVI of its box rose.
- In South Wollo and at Mt. Hinda Haswa the photographs show greening, but the NDVI fell.
- Over the Tigray highlands as a whole, the sign agrees with the photographs, but the test finds no trend (p 0.14).

The directions are the same under each sensor correction. Four records cannot choose a rule. Possible reasons for the disagreement, none of them tested yet:
- **A box holds more than what was photographed.** Des'a's 105,172 ha are about a quarter of its box.
- **The two measure different things.** The photographs show woody cover in the dry season, while a year's NDVI follows crops, grass and that year's rain.
- **The end years tilt the trend.** A span that starts or ends in an unusually wet or dry year leans that way.

### Using the REST API

Install the API's extras, then start the server:

```bash
pip install -e ".[api]"
uvicorn groundshift.api.app:app --reload
# API is now available at http://localhost:8000
# OpenAPI docs at http://localhost:8000/docs
```

Key endpoints:

| Endpoint | What it returns |
|---|---|
| `GET /api/v1/crops` | All available crop profiles |
| `GET /api/v1/crops/coffee` | Coffee's `thresholds`: for coffee, wheat, maize and cacao only part of what is scored (the annual rainfall `--rainfall annual` scores, and wheat's frost index); their seasons, water balance and constraints are not included |
| `GET /api/v1/regions` | All named regions with bounding boxes |
| `GET /api/v1/plugins` | All plugins with `available` or `unavailable` status based on data files present |
| `GET /api/v1/crops/coffee/emerging?region=ethiopia` | Pre-computed opportunity zones for coffee in Ethiopia |
| `GET /api/v1/crops/coffee/transitions` | Other crops ranked by the Jaccard overlap of their `thresholds` with coffee's, from the profiles as written. It has no region or climate, so it is not Prescribe's ranking, and it compares wheat, maize, cacao and coffee on annual rainfall alone |
| `GET /api/v1/packages/coffee/ethiopia` | Download a pre-generated MBTiles file for offline use |

The `/api/v1/plugins` endpoint is useful for checking which plugins are active before running an analysis. If a plugin shows `unavailable`, the corresponding data file is missing from `data/plugin_data/` and the plugin will not fire.

---

### Generating Offline Packages

Offline packages are for teams working with CivTAK or in low-connectivity field environments.

**Generate a pre-computed opportunity zone export (JSON):**

```bash
python scripts/export_emerging.py --crop coffee --region ethiopia
# Output: data/results/emerging/coffee_ethiopia.json
# Available via GET /api/v1/crops/coffee/emerging?region=ethiopia
```

Each zone the endpoint returns carries what its file records: the climate dataset and models, the baseline, the water regime (rain-fed), the profile's caveats, and the trend rule that judged its confidence (`trend_rule`, e.g. `"significance, alpha 0.05"`). With `--imagery landsat` it also carries what its cells showed (`trend`: the median slope in NDVI a year, and the size rule's `floor` and the test's `p` where read). The export takes the CLI's `--imagery`, `--trend-rule` and `--trend-alpha`. A file exported before any of these were recorded says it was not; re-run the export to record them.

**MBTiles and KMZ (planned).** Writers for both formats exist: `scripts/export_mbtiles.py` (a zoomable tile archive, zoom 4–10, one overlay colour) and `scripts/export_kmz.py` (one polygon per zone cell, for CivTAK's polygon overlays). They are Python functions with no command line. They take a zone mask grid in degrees (the engine's `y`/`x`, or `lat`/`lon`), not the JSON above, and nothing calls them yet. The tiles paint only the mask's own cells, with rows spaced as web maps space them (web mercator). Wiring them into a run is planned.

An MBTiles file placed in `data/mbtiles/` as `<crop>_<region>.mbtiles` can be downloaded through `GET /api/v1/packages/<crop>/<region>`. Either id may hold an underscore: the listing splits the name after a known crop (a profile in `crop_profiles/`) or before a registered region, so `wine_grape_central_america` reads as `wine_grape` and `central_america`. A name with one underscore splits only one way. One that could split more ways (an unknown crop and an unknown region, both with underscores) is not listed.

---

### Adding a New Crop

Adding a crop requires only a YAML file in `crop_profiles/`. Copy an existing profile and fill in:

1. `crop_id`, `name`, `scientific_name` (`--crop` takes the file name)
2. `climate_envelope.thresholds` — the variables the crop is scored on, with viable and optimal ranges (or GAEZ seasons, for a crop GAEZ models)
3. `threshold_sources` — a citation for every threshold, or a reason under `uncited`; the loader refuses a profile that has neither
4. `calibration_anchors` — at minimum one origin center and one production reference

See the full crop profile specification in [PLUGIN.md](PLUGIN.md).

---

### Checking Which Plugins Are Active

```bash
# Via the API (start the server first):
curl http://localhost:8000/api/v1/plugins

# Response shows each plugin's status:
# {
#   "plugins": [],
#   "total": 0
# }
```

No plugin ships today, so the list is empty. Once one does, `unavailable` means its data file is missing from `data/plugin_data/`. The CLI's `plugins:` line, printed with every describe, predict and prescribe result, is the record of what changed a score.

---

### Running Tests

```bash
# Full test suite
pytest

# What CI runs: unit and science tests, no data files required
pytest -m "not integration"

# Integration tests on real data (WorldClim, CMIP6, GAEZ, Monfreda, Prindex, ERA5);
# each test skips when its data is not on disk
pytest -m integration
```

CI also checks the commands in these docs. `tests/unit/test_doc_commands.py` reads every ```` ```bash ```` block in the README and `docs/`. It parses each `groundshift run` line with the CLI's own parser and checks that the crop and region exist. It checks that each `python scripts/...` line names a script that has a command line taking the options shown. It does not run them. Whether the output a doc shows is still what a run prints is checked by rerunning the commands on real data.

For the mutation audit (end-of-development quality check):

```bash
python scripts/mutation_audit.py --sample 45 --seed 42
```

This runs randomly sampled operator mutations (45 candidates across 8 core files today; `--sample` defaults to 50) and reports any that survive (no test caught the change). It edits the target files in place and restores them, so run it from the repository root on a clean tree. Survivors are worth investigating — they may indicate test gaps, or they may indicate the mutation doesn't change behaviour in a meaningful way.
