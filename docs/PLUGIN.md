# Groundshift — Plugin Development Guide

This document is for anyone who wants to build a Groundshift plugin. You do not need to understand the core pipeline to write a plugin. You need to understand this document.

For project context, see [README.md](../README.md).
For system architecture, see [ARCHITECTURE.md](ARCHITECTURE.md).
This guide is about plugins to the engine. The QGIS plugin, which runs Groundshift from inside QGIS, is a different thing: see [USAGE.md](USAGE.md).

---

## What a Plugin Does

Groundshift's core pipeline computes crop suitability from climate projections and satellite imagery. A plugin adds an additional evidence layer — pest and disease risk, frost events, groundwater stress, or anything else that changes how suitable a location is for a given crop.

Plugins do not replace the core calculation. They submit **modifiers**, factors between 0 and 1 with a probability and a confidence, which the core aggregator combines with the base score in the describe and predict phases. A modifier can only lower the score, never raise it above the climate envelope's. What Prescribe shows beside its recommendations, such as land tenure, is not a plugin: it is context (`groundshift/core/context`), cited and never multiplied into a score. This keeps the core stable and the plugin simple.

No plugin ships today. Seven did until December 2026; they were retired because they counted the envelope's own variables twice, used annual means for what happens on single days, rested on numbers no one had cited, or matched almost nothing in their data (see [Retired plugins](#retired-plugins), which also says what a sound version of each would need).

A plugin author's job is:
1. Know something the core doesn't (pest spread risk, aquifer depletion, frost frequency)
2. Express that knowledge as a spatial modifier for a given crop, region, and time range
3. Explain it in plain language for the reports that reach farmers and cooperatives

---

## The Plugin Contract

Every plugin implements the same Python abstract base class:

```python
# groundshift/plugins/base.py (abridged)
from abc import ABC, abstractmethod

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.layer_data import LayerData
from groundshift.models.plugin_metadata import PluginMetadata
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.time_range import TimeRange

class GroundshiftPlugin(ABC):

    @property
    @abstractmethod
    def metadata(self) -> PluginMetadata:
        """
        Declare your plugin's identity and requirements.
        See PluginMetadata spec below.
        """

    @abstractmethod
    def validate_config(self, crop_profile: dict) -> bool:
        """
        Return True if your plugin can run for this crop.
        Return False (do not raise) if it cannot.

        Example: a coffee leaf rust plugin should return False
        for wine_grape or wheat.
        """

    @abstractmethod
    def fetch_data(
        self,
        region: BoundingBox,
        time_range: TimeRange
    ) -> LayerData:
        """
        Retrieve whatever external data your plugin needs.
        Return it as a LayerData object, with provenance naming the
        dataset, its period and (for a projection) its scenario.

        time_range is the run's own: in predict it carries the projection's
        scenario and horizon_year. Data that depends on them must be the
        data for those values; if you have none, raise FileNotFoundError
        naming the file and how to make it. Never fall back to a default
        scenario or year: the score would be labelled with one period and
        computed from another.

        Keep I/O here — keep score() pure.

        The layer may be on its own longitude/latitude grid (1°, 0.1°, ...),
        latitude in either order: read NetCDF files with
        plugins.layer_io.read_layer. Before score() sees it, the scorer puts
        the layer on the suitability score's cells (an area average,
        core/grid.py on_grid), so score() works cell by cell on the score grid.
        A modifier on any other grid is refused rather than combined.
        """

    @abstractmethod
    def score(
        self,
        layer_data: LayerData,
        crop_profile: dict
    ) -> SuitabilityModifier:
        """
        Compute and return a SuitabilityModifier.

        factor_value: xr.DataArray, values in [0.0, 1.0]
            Severity of the stressor at each grid cell.
            0.0 = stressor eliminates viability entirely at that cell.
            1.0 = stressor has no effect.

        probability: xr.DataArray, values in [0.0, 1.0]
            Likelihood the stressor occurs at each cell this season/horizon.

        confidence: xr.DataArray, values in [0.0, 1.0]
            Certainty of both the factor and probability estimates.
            Use lower values when data is sparse or methodology is uncertain.
            Be honest — a low-confidence modifier with correct sign is
            more useful than an overconfident wrong one.

        All three must be xr.DataArray grids on the layer's grid. For one value
        everywhere, build it on that grid: xr.full_like(layer_data.data, 0.8).
        """

    @abstractmethod
    def describe(self, score: SuitabilityModifier) -> str:
        """
        Return a plain-language explanation of what this modifier means.
        This text appears in reports read by NGO partners and cooperatives.

        Write for a non-technical reader. Avoid jargon.
        Be specific about what the modifier reflects.

        Good: "Elevated coffee leaf rust risk due to favorable humidity
               and temperature conditions in this zone. Historical outbreak
               records show three events in the past decade."

        Acceptable: Contextual numbers embedded in a plain-language sentence
               are fine — e.g. "GRACE anomaly of -42cm indicates severe
               depletion." The number supports the sentence; it is not the
               sentence. What to avoid is leading with or centering raw
               score values as if they are self-explanatory.

        Bad: "Pest modifier: -0.31 (confidence: 0.72)"
        """
```

---

## Rules every plugin keeps

These are the same rules the climate envelope keeps (ARCHITECTURE.md, "Provenance").

1. **Run only in the phases you name**, describe and/or predict. Context for Prescribe's recommendations is not a plugin (see `groundshift/core/context`).
2. **Use the run's own period and scenario, or refuse.** See `fetch_data` above.
3. **Name your data.** `LayerData.provenance` is printed with every result your plugin changes.
4. **Cite every threshold.** A number that decides a score, whether it is a profile key your plugin reads or a constant in your code, needs a source in the code and in this document, as envelope thresholds do. If no source exists, say so with the number rather than leave it bare.
5. **Measure something the envelope does not.** A plugin that scores annual rainfall or annual mean temperature again counts the same variable twice.
6. **Match the measure to the harm.** Frost, heat and disease happen on days and nights, not in monthly or annual means. A plugin for them needs daily (or hourly) data.

---

## Data Models

### PluginMetadata

```python
@dataclass
class PluginMetadata:
    plugin_id: str              # Unique identifier, snake_case: "pest_disease_coffee"
    name: str                   # Human-readable: "Coffee Leaf Rust Risk"
    version: str                # Semantic version: "0.1.0"
    description: str            # One paragraph: what the plugin measures
    author: str
    compatible_crops: list[str] # Crop ids it is meant for (["*"] for all); informational:
                                # validate_config decides whether it runs
    data_sources: list[str]     # Names of the data it uses; informational
    requires_network: bool      # True if fetch_data calls external APIs; informational
    phase_applicability: list[str]  # one or both of "describe", "predict"
                                    # The scorer runs a plugin only in the phases it
                                    # names; anything else, prescribe included, is
                                    # refused when the metadata is built.
    threat_tier: str = "stress" # "existential" | "stress" | "custom"; anything else is refused
    custom_weight: float = 1.0  # the exponent for the custom tier
```

How the tiers combine (`core/aggregator.py`; ARCHITECTURE.md, "Plugin Threat Tiers"). Each modifier first becomes an effective factor, `effective = 1 − probability × (1 − factor_value)`. Then:
- **existential:** the score is capped at the effective factor (`min(envelope, effective)`).
- **stress:** the score is multiplied by it.
- **custom:** the score is multiplied by `effective ** custom_weight`.

The tier and weight the aggregator uses are the ones in the modifier's `metadata` (below).

### BoundingBox

```python
@dataclass
class BoundingBox:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float
    crs: str = "EPSG:4326"
```

### TimeRange

```python
@dataclass
class TimeRange:
    start: datetime
    end: datetime
    scenario: str | None = None   # "ssp245" | "ssp585" | None for historical
    horizon_year: int | None = None  # 2040 | 2060 | 2100 | None for current
```

### LayerData

```python
@dataclass
class LayerData:
    plugin_id: str
    region: BoundingBox
    time_range: TimeRange
    data: xr.DataArray          # The layer, a longitude/latitude grid (y, x); the
                                # scorer puts it on the score's cells before score()
    metadata: dict              # Anything score() needs: units, retrieval timestamp
    provenance: str             # Required: the dataset, its period and, for a
                                # projection, its scenario, e.g.
                                # "CHIRPS v2.0 daily rainfall, 1981-2010".
                                # A blank one is refused.
```

Every output names its data. The scorer collects one line per plugin that ran, `name: provenance`, into `SuitabilityResult.plugins`, and the CLI prints them with every score they changed:

```
  plugins:
    - Your Plugin Name: CHIRPS v2.0 daily rainfall, 1981-2010
```

or `plugins: none` when no plugin ran.

### SuitabilityModifier

```python
@dataclass
class SuitabilityModifier:
    plugin_id: str
    region: BoundingBox
    factor_value: xr.DataArray  # [0.0, 1.0] — severity if stressor occurs
                                #   0.0 = stressor eliminates viability entirely
                                #   1.0 = stressor has no effect
    probability: xr.DataArray   # [0.0, 1.0] — likelihood stressor occurs at each cell
    confidence: xr.DataArray    # [0.0, 1.0] — certainty of factor and probability estimates
    metadata: dict              # Must include "threat_tier" (see Threat Tiers below).
                                # Include "custom_weight" if threat_tier is "custom".
```

`factor_value`, `probability`, and `confidence` are `xr.DataArray` grids, one value per
cell of the score's grid; each value outside 0–1 is refused. Build a modifier that is the
same everywhere on that grid, with `xr.full_like(layer_data.data, 0.8)`. A bare array
such as `xr.DataArray([[0.8]])` is refused: it has no coordinates to place its cells, and
its dimensions (`dim_0`, `dim_1`) would broadcast into extra dimensions.

**The three fields are not redundant.** A plugin can be highly confident (`confidence=0.9`)
that Coffee Leaf Rust would devastate a zone if it arrived, while the arrival probability
this season is low (`probability=0.15`). Conflating these misrepresents both the science
and the uncertainty. See ARCHITECTURE.md for the full aggregation formula.

**Threat tiers must be declared in `metadata`:**

```python
metadata={
    "threat_tier": self.metadata.threat_tier,   # "existential" | "stress" | "custom"
    "custom_weight": self.metadata.custom_weight,  # required if tier is "custom"
}
```

The aggregator reads `metadata["threat_tier"]` to route each modifier into the correct
tier. If `threat_tier` is missing from `metadata`, or names anything but existential or
custom, the modifier is treated as stress-tier, whatever the plugin declared. Always copy these fields
from `PluginMetadata` into the modifier's `metadata` dict in your `score()` method.

---

## Minimal Working Example

Here is a small plugin, illustrative and not shipped: frost nights from daily minimum temperature, read from a file prepared for each period and scenario. The limit and its citation come from the crop profile, so the plugin holds no uncited numbers.

```python
# groundshift/plugins/frost_nights.py  (illustrative)

from pathlib import Path

import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.layer_data import LayerData
from groundshift.models.plugin_metadata import PluginMetadata
from groundshift.models.suitability_modifier import SuitabilityModifier
from groundshift.models.time_range import TimeRange
from groundshift.plugins.base import GroundshiftPlugin
from groundshift.plugins.layer_io import read_layer


class FrostNightsPlugin(GroundshiftPlugin):
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = Path(data_dir)

    @property
    def metadata(self) -> PluginMetadata:
        return PluginMetadata(
            plugin_id="frost_nights",
            name="Frost nights",
            version="0.1.0",
            description="Share of years with a night below the crop's frost limit.",
            author="Your Name",
            compatible_crops=["*"],
            data_sources=["a daily minimum temperature dataset"],
            requires_network=False,
            phase_applicability=["describe", "predict"],
            threat_tier="stress",
        )

    def validate_config(self, crop_profile: dict) -> bool:
        # Opt out unless the profile gives a limit with its source.
        frost = crop_profile.get("frost_nights", {})
        return "below_c" in frost and bool(frost.get("source"))

    def fetch_data(self, region: BoundingBox, time_range: TimeRange) -> LayerData:
        # The run's own period: a projection names its scenario and horizon.
        period = (
            f"{time_range.scenario}_{time_range.horizon_year}"
            if time_range.scenario
            else "baseline"
        )
        path = self._data_dir / f"frost_nights_{period}.nc"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run your ingest script for {period}")
        return LayerData(
            plugin_id="frost_nights",
            region=region,
            time_range=time_range,
            data=read_layer(path, region),
            metadata={"units": "share of years"},
            provenance=f"{path.name}: daily minimum temperature, {period}",
        )

    def score(self, layer_data: LayerData, crop_profile: dict) -> SuitabilityModifier:
        share = layer_data.data.clip(0.0, 1.0)  # share of years with a frost night
        return SuitabilityModifier(
            plugin_id="frost_nights",
            region=layer_data.region,
            factor_value=xr.zeros_like(share),  # a frost night kills the season's growth
            probability=share,
            confidence=xr.full_like(share, 0.7),  # a judgement, not a measurement: say so (rule 4)
            metadata={"threat_tier": self.metadata.threat_tier},
        )

    def describe(self, score: SuitabilityModifier) -> str:
        share = float(score.probability.mean())
        return f"In about {share:.0%} of years this area has a night cold enough to damage the crop."
```

---

## Crop Profile Specification

If you are adding a new crop rather than a plugin, you need a YAML crop profile. The pipeline is generic — adding a crop means writing a YAML file, not touching code.

### Minimal profile (currently implemented)

A working profile needs something to score (`climate_envelope.thresholds`, or seasons, below), and a source for every threshold (`threshold_sources`, or a reason under `uncited`; see [Cite every threshold](#cite-every-threshold)): the loader refuses a profile without them.
Each threshold variable maps to a `ClimateDataSource` variable name and defines a trapezoid
scoring range: scores 1.0 inside the optimal band, 0.0 outside the viable range, interpolated
in between.

```yaml
# crop_profiles/your_crop.yaml

crop_id: your_crop                       # the crop's id in results; --crop takes the file name
name: Your Crop Display Name
scientific_name: Species name
# Optional: the crop in the reference datasets
# gaez_crop_code: MZE                    # GAEZ v5 suitability index layer (--gaez)
# gaez_climate_code: MAIZ                # GAEZ v5 climate-only layer (fc0, --gaez)
# monfreda_crop: maize                   # Monfreda et al. 2008 crop map: anchors judged where grown

climate_envelope:
  thresholds:
    mean_annual_temp_c:                  # must match a ClimateDataSource variable name
      viable_min: 15.0
      optimal_min: 18.0
      optimal_max: 24.0
      viable_max: 30.0

    annual_precipitation_mm:
      viable_min: 1200.0
      optimal_min: 1500.0
      optimal_max: 2500.0
      viable_max: 3000.0

threshold_sources:
  mean_annual_temp_c: "where these numbers come from: author, year, table"
  annual_precipitation_mm: "..."
```

The threshold variable names must match variables the active `ClimateDataSource` provides:

| Variable | Meaning | WorldClim (baseline and CMIP6 future) | ERA5 |
|---|---|---|---|
| `mean_annual_temp_c` | Mean annual temperature | bio 1 | ✓ |
| `warmest_month_max_temp_c` | Maximum temperature of the warmest month (mean daily maximum) | bio 5 | — |
| `coldest_month_min_temp_c` | Minimum temperature of the coldest month (mean daily minimum): frost, and the cool nights some crops need | bio 6 | — |
| `warmest_quarter_temp_c` | Mean temperature of the warmest quarter | bio 10 | — |
| `annual_precipitation_mm` | Annual precipitation | bio 12 | ✓ |
| `altitude_m` | Elevation (does not change with climate) | elev | ✓ |
| `growing_season_temp_c` | Mean temperature over April–October north of the equator, October–April south (Jones 2006) | computed from the monthly means | — |
| `dry_months` | Months with rainfall below a fraction of ET0 (`climate_variables.yaml`: 0.5, FAO's growing-period rule) | computed from the monthly means and the run's ET0 | — |
| `frost_index` | Air frost index (Nelson and Outcalt 1987), GAEZ v4's measure of permafrost: 0 with no month at or below 0 °C; above 0.570 discontinuous, above 0.625 continuous permafrost | computed from the monthly means | — |
| `relative_humidity_fraction`, `relative_humidity_lowest_month_fraction` | Mean and lowest monthly relative humidity, 0–1 (FAO-56 Eqs. 11, 12, 19); a perennial's `humidity` limits read them | WorldClim's 1970–2000 vapour pressure, held for every period | — |

**ET0 is a run setting, not a profile's.** `dry_months`, the crop water balance and the agro-climatic constraints read reference evapotranspiration. Its method (Penman-Monteith by default, Hargreaves an option) and the wind's measurement height are set once in `climate_variables.yaml`, so every crop in a run is judged the same way, and the output names them.

A source asked for a variable it does not provide raises `UnsupportedVariableError`, and the CLI says which source lacks which variable.

**Units.** Every variable name ends in its unit: `_c` (degrees Celsius), `_mm`, `_m` or `_months`, `_index` for a ratio from 0 to 1, or `_fraction` for a share from 0 to 1 (such as relative humidity). Write thresholds in those units. The loader refuses other names, temperatures beyond ±60 (almost certainly Fahrenheit; convert with (°F − 32) × 5/9), negative rainfall and an index or fraction outside 0–1 (57 written for 0.570).

**One-sided thresholds.** A limit that applies on one side only, such as a heat limit, leaves the other side open with YAML's `-.inf` (or `.inf`):

```yaml
warmest_month_max_temp_c:
  viable_min: -.inf   # no lower limit
  optimal_min: -.inf
  optimal_max: 30.0
  viable_max: 35.0
```

The API reports an open side as `null`, and the transition recommender leaves one-sided variables out of its overlap score, since an open range has no width to compare.

**Match the variable to what the source measured.** A threshold for air temperature during growth (e.g. "above 30 °C reduces shoot growth") belongs on a variable that captures the hot season, such as `warmest_month_max_temp_c`, not on an annual mean that averages the heat away.

**Choose variables that match how the crop is grown.** Annual means suit crops grown year-round in climates with little seasonality (tea). Coffee and cacao, also grown year-round, are now scored as GAEZ's perennials, on the year's daily temperatures (below). They fail for crops grown in one season of a seasonal climate: under an annual-mean profile, Iowa maize (8.6 °C annual mean, ~24 °C summers) scored 0.00. Maize then scored `warmest_quarter_temp_c`, and now GAEZ's maize types (`gaez_seasons`, below).

**Crops whose limits describe their own season** (FAO Ecocrop's temperatures and cycle lengths) can be scored by Ecocrop's planting-window method instead of a fixed variable. Groundshift follows Hijmans's Recocrop code (`core/envelope/ecocrop.py`): the season lasts the shortest crop cycle plus up to 30 days, rounded to 15; each half-month of it must sit within the limits; the cell scores its best planting date. The season score is combined with the profile's other thresholds by minimum. No shipped profile uses it now: wheat did until December 2026, when it took GAEZ's wheat types (below).

```yaml
climate_envelope:
  growing_season:
    method: ecocrop
    crop_cycle_days: {min: 90, max: 250}           # Ecocrop GMIN, GMAX
    mean_temp_c: {viable_min: 5.0, optimal_min: 15.0, optimal_max: 23.0, viable_max: 27.0}
    killing_temp_c: -20.0                           # optional; checked against monthly mean minimum
    # season_rain_mm: {...}                         # optional; Recocrop divides it over the season
  thresholds:
    annual_precipitation_mm: {...}
threshold_sources:
  growing_season: "..."                             # cited like any threshold
```

**Crops that rest through winter** (winter wheat, winter barley) can add GAEZ v4's winter-crop test (`core/envelope/winter.py`; FAO & IIASA 2021, Model Documentation): a single winter of days below `dormancy_below_c`, at most `dormancy_max_days`, whose coldest day stays above the cold-kill limit for its continentality; enough vernalization over the winter plus `after_days`; then the best of the crop's cycles by heat units above 0 °C after the winter. Like a GAEZ crop type (below), it may name the thermal climates GAEZ keeps it out of (`not_in`; winter wheat is grown in the subtropics and temperate zone only, Table A4-6.1). A profile with more than one season scores, in each cell, the best of them, as GAEZ v4 scores wheat by the best of its wheat types. The loader refuses limits that can't be true (vernalization temperatures out of order, a cycle longer than a year, heat units that do not rise).

```yaml
climate_envelope:
  winter_season:
    method: gaez_winter
    dormancy_below_c: 5.0                            # GAEZ v4, Ch. 4
    dormancy_max_days: 200
    cold_kill_c: {oceanic: -8.0, continental: -11.0} # Table A4-3.2 note
    vernalization: {tvn: -1.0, tvopt: 5.0, tvx: 15.0, vd0: 10.0, vd100: 45.0, after_days: 60}  # Table A4-4.1
    not_in: [tropical lowland, tropical highland, boreal, arctic]   # optional; Table A4-6.1
    cycles:                                          # Table A4-1.3: pre + post dormancy days
      - {pre_days: 40, post_days: 120, heat_units: [1400, 1500, 2200, 2500]}  # range low, optimum low, optimum high, range high
threshold_sources:
  winter_season: "..."
```

**GAEZ crop types** (`core/envelope/gaez_profile.py`) are a list, `gaez_seasons`, each one of GAEZ v4's crop types with its numbers copied from GAEZ's tables: cycles and heat units (Table A4-6.1), the days allowed in each 5 °C class of the rising and falling year (Table A4-3.3), and the thermal climates it is kept out of (Table 3-1). Every day of a calendar must be above 5 °C, since GAEZ grows only hibernating crops on colder days (Ch. 4). Optional keys: `trend` (`upward` or `downward`), the temperature trend the start day must fall on; `lgpt5_min_days`, the days a year above 5 °C the type needs (GAEZ's LGPt5); and a constraint written `at_least` rather than `at_most`, for days a type needs rather than days it tolerates. A not-suitable threshold may be `null` for none. Season names must be unique within a profile, since every output names the season. A type may also need a number of days a year whose minimum is below a limit (`min_temp_days`: GAEZ's NDN16 for tropical wheat, at least 120 days below 16 °C for the optimum), read from the seasonal curve of monthly minimums. Each cell scores the best of all its seasons, as GAEZ scores a crop by the best of its types. Each season names its `water:` crop type, judged by the profile's `water_balance` (GAEZ v4's crop water balance, `core/envelope/crop_water.py`; stages, Kc and Ky per crop type from Table A4-2.1), and its `agro_climatic:` crop type, whose losses to too much rain and to frost come from `agro_climatic_constraints` (`core/envelope/agro_climatic.py`, GAEZ's Appendix 5-1). The constraints need a water balance, for its soil; a rain-fed run then drops both sides of the profile's rainfall totals, and a profile that would judge too much rain twice is refused.

**How a rain-fed run judges water** is a run option. `--rainfall balance`, the default for a profile with a water balance, judges water by the balance and drops the lower side of every rainfall total, so a shortfall is not counted twice. `--rainfall annual` judges it by the profile's rainfall limits as written, and is the only choice for a profile without a balance. `--water irrigated` drops every water variable and says that water supply is not assessed. The agro-climatic constraints stay, with GAEZ's irrigated losses.

```yaml
climate_envelope:
  water_balance:
    method: gaez
    soil_water_mm: 100.0                             # GAEZ's reference soil
    depletion_fraction: 0.55                         # FAO-56 Table 22
    crop_types:                                      # Table A4-2.1
      tropical maize: {stages_pct: [15, 30, 0, 13, 27, 15], kc: [0.30, 1.20, 0.35], ky: [0.40, 0.40, 0.40, 1.50, 0.50, 0.20], ky_total: 1.25}
  gaez_seasons:
    - method: gaez_profile
      name: tropical lowland maize
      not_in: [tropical highland, temperate, boreal, arctic]   # Table A4-6.1
      cycles:
        - {days: 105, heat_units: [2250, 2450, 3675, 4200]}    # range low, optimum low, optimum high, range high
      constraints:                                   # Table A4-3.3: fractions of the cycle (optimum, sub-optimum, not suitable)
        - {days_in: [L6a, L6b], at_most: [0, 0, 0]}
      # min_temp_days: {below_c: 16, at_least: [120, 10, 10]}  # optional, days a year (tropical wheat's NDN16)
      water: tropical maize                          # a water_balance crop type
      agro_climatic: Maize (tropical lowland cultivars)   # GAEZ's crop type in Appendix 5-1
  agro_climatic_constraints:
    method: gaez
    input_level: low                                 # low, intermediate or high; --inputs overrides
threshold_sources:
  water_balance: "..."
  gaez_seasons: "..."
  agro_climatic_constraints: "..."
```

**Perennials** (`core/envelope/perennial.py`) are `gaez_seasons` entries with `method: gaez_perennial`, scored over the year as GAEZ scores its perennials (Appendix 4-3; cacao's two cocoa types and coffee's arabica): heat units over the year, the year's days in each 5 °C class as fractions of 365, and relative humidity limits (`humidity`), scored by GAEZ's Type A function. Humidity comes from the climate source's held humidity (`core/envelope/humidity.py`: WorldClim's 1970–2000 vapour pressure, the same for every period). Rain-fed, `water: {harvest_index: [alpha, beta]}` is GAEZ's rule for a short growing period (Ch. 4, Table 4-1), read on the reference balance of the profile's `water_balance`, which then needs no `crop_types`. A perennial whose frost row in Appendix 5-1 sits under another cycle names it (`frost_cycle_days`). Humidity limits are held at WorldClim's 1970–2000 normals in every period, and every output says so. Cacao is the example (abridged: `crop_profiles/cacao.yaml` also has its hybrid type, `agro_climatic_constraints` and `threshold_sources`):

```yaml
climate_envelope:
  water_balance: {method: gaez, soil_water_mm: 100.0, depletion_fraction: 0.5}   # GAEZ's reference balance
  gaez_seasons:
    - method: gaez_perennial
      name: cocoa (comun)
      cycle_days: 300                                # Table A4-6.1
      heat_units: [7750, 8500, 9750, 10950]          # over the year
      not_in: [tropical highland, temperate, boreal, arctic]
      constraints:                                   # Table A4-3.10: fractions of 365 days
        - {days_in: [L4a, L4b], at_most: [0, 0.167, 0.167]}
      humidity:                                      # Table A4-3.10; fractions, Type A
        - {variable: relative_humidity_lowest_month_fraction, at_least: [0.50, 0.45, 0.40]}
      water: {harvest_index: [90, 180]}              # Table 4-1: (min(LGP, cycle) - 90) / 180, at most 1
      agro_climatic: Cocoa (comun)
      frost_cycle_days: 365                          # Appendix 5-1's frost row
```

Appendix 5-1 is CC BY-NC 4.0, so it is not shipped: `python scripts/ingest/download_gaez_tables.py` downloads it, and the run refuses, with that instruction, until it has. A season whose crop type or cycle the tables do not have is refused by name before anything is scored.

### Cite every threshold

Every threshold variable needs an entry in `threshold_sources` saying where its numbers come from. The default source is GAEZ v4's tables where GAEZ models the crop, and FAO Ecocrop otherwise (available as a data table in the Recocrop R package, Hijmans). An organisation with better local data, or a profile for a specific cultivar, should write its own profile file citing its own source rather than editing a shared one.

```yaml
threshold_sources:
  mean_annual_temp_c: >-
    Optimum 18-25 °C: De Costa, Mohotti & Wijeratne (2007), Ecophysiology of
    tea, Braz. J. Plant Physiol. 19(4):299-332, ...
```

Revised profiles are checked against their calibration anchors and the FAO GAEZ v5 comparison (`--gaez`) before and after the change.

**When nobody has published a number.** A threshold without a source is allowed, but it must say so: list it under `uncited` with the reason instead of `threshold_sources`. A limit the crop is known to have but that the profile does not score goes under `not_scored`, with the reason. Both are printed with every result.

```yaml
uncited:
  altitude_m: "unrevised profile: written in the first version with no recorded source"
not_scored:
  frost: >-
    trees are killed near -10 °C ..., but monthly mean minimums cannot show single cold nights.
```

The loader refuses a profile it cannot trust: a threshold with neither a citation nor an `uncited` reason (or both), an empty reason, thresholds out of order (viable_min <= optimal_min <= optimal_max <= viable_max), an optimum count of months outside 0–12, Fahrenheit, or negative rainfall. Seasons, water balances and constraints are checked the same way, and a season whose numbers cannot be true is refused by name. Values that are possible but unusual run with a caveat: an optimum outside the range the variable takes anywhere on land (WorldClim 1970–2000, 60°S–84°N). The rule is: refuse what can't be true, flag what might not be. Requiring every number would push people to invent plausible ones, which is worse than an honest blank.

### Calibration anchors

Calibration anchors are permanent reference zones that every describe run scores and
alerts on when scores drop below their floors. The floors (0.70 and 0.60) are Groundshift's
own choice; no source sets them.

```yaml
# Calibration anchors: permanent historical and scientific reference points.
# These exist to validate model output — NOT to declare current suitability.
# A region can be a calibration anchor and a climate stress zone simultaneously.
#
# NEVER REMOVE an anchor, even if the region becomes severely climate-stressed.
# A degrading anchor is either the most important signal in the dataset,
# or evidence of a model error. Either way, you need it.
calibration_anchors:
  - id: yirgacheffe_sidama               # unique id, snake_case
    name: Yirgacheffe / Sidama           # human-readable name for output
    role: origin_center                  # origin_center | production_reference | stress_reference
    bbox: [37.90, 5.84, 39.14, 7.17]    # [min_lon, min_lat, max_lon, max_lat]
    notes: "Coffea arabica origin. Declining scores here are the most important
            signal the platform can produce."
    bbox_source: "Sidama and Gedio zones, geoBoundaries ETH ADM2 ..."  # optional: where the box comes from
    elevation_m: [991, 2263]             # optional: judge only cells in this band (metres, inclusive)
    elevation_source: "Moat et al. 2017 ..."  # required with elevation_m: where the band comes from

  - id: colombia_huila
    name: Colombia Huila
    role: production_reference           # alert if score < 0.60
    bbox: [-76.5, 1.5, -74.5, 3.0]
    notes: "Premium Colombian arabica. Active export at scale."

  - id: central_america_stress
    name: Central America Pacific Coast
    role: stress_reference               # no minimum — declining score confirms model
    bbox: [-90.0, 13.0, -87.0, 15.0]
    notes: "Documented stress zone. High scores here would point at the model."
```

**Role semantics:**

| Role | Expected minimum score | Alert behaviour |
|---|---|---|
| `origin_center` | 0.70 | Alert if score < 0.70 |
| `production_reference` | 0.60 | Alert if score < 0.60 |
| `stress_reference` | None | Never alerts — declining score is confirmation |

**Water regime.** An anchor whose crop is irrigated says so, with how we know. It is judged only in irrigated runs (`--water irrigated`), and rain-fed anchors only in rain-fed runs; the other runs print "not judged" and why. An irrigated production zone tells you nothing about rain-fed suitability.

```yaml
  - id: mendoza_argentina
    role: production_reference
    water: irrigated                     # rainfed (default) | irrigated
    water_source: >-                     # required when irrigated
      "These [rivers] provide water for ... irrigated lands, composed of vineyards" ...
```

**Elevation band.** Where the crop map can't place a crop (national statistics only), an anchor can be limited to a published elevation range. Only cells within `elevation_m` (inclusive, by WorldClim's elevation on the score grid) are judged, and the output says so: `cells at 991-2263 m only (43 cells)`. `elevation_source` is required, and loading refuses a band that isn't two numbers or doesn't run low to high (`CalibrationAnchor`). A band where the box has no cells scores `n/a`, not an alert. Use a range measured where the crop grows (a field survey, say), not one read off a climate model, or the anchor stops being an independent check.

Anchors outside the current run region produce `n/a (outside region)` — not an alert.
This is safe: `NaN < 0.70` is `False` in Python.

### Full profile (planned fields)

Fields for imagery analysis and emergence detection, planned for later. Nothing reads them
yet, and their numbers are placeholders, not cited values.

```yaml
# ── Imagery ───────────────────────────────────────────────────────────────────
# (Planned — Describe phase imagery pipeline)
imagery:
  ndvi_healthy_threshold: 0.55
  ndvi_stress_threshold:  0.40
  ndvi_failure_threshold: 0.25
  optimal_composite_season: dry_season
  change_detection_bands: [B8, B4, B3]
  min_trend_years: 10

# ── Emergence criteria ────────────────────────────────────────────────────────
# (Planned — Prescribe phase)
emergence_criteria:
  min_suitability_score: 0.65
  min_suitability_trend_years: 5
  model_imagery_agreement: required
  min_confidence: 0.60
  max_current_cultivation_density: 0.05
```

---

## Plugin Registry

Plugins register automatically when their data files are present in `data/plugin_data/`. There is no configuration file to edit, but a new plugin is added in two places in code (below).

The registration logic lives in `groundshift/plugins/auto_registry.py`:

```python
def build_plugin_registry(plugin_data_dir: Path) -> PluginRegistry:
    registry = PluginRegistry()
    # No plugin ships today. A new one adds a check like:
    # if any(plugin_data_dir.glob("frost_nights_*.nc")):
    #     registry.register(FrostNightsPlugin(plugin_data_dir))
    return registry
```

To ship a new plugin:

1. Implement `GroundshiftPlugin` and place the file in `groundshift/plugins/`. Its constructor takes the data folder, `YourPlugin(plugin_data_dir)`, which is how the API's plugins endpoint builds it.
2. Define a sentinel file pattern that uniquely matches your plugin's data files (e.g. `my_plugin_variable_*.nc`).
3. Add a glob check for that pattern in `build_plugin_registry`.
4. Add `(YourPlugin, "my_plugin_variable_*.nc")` to `_KNOWN_PLUGINS` in `groundshift/api/routes/plugins.py`, so the API's plugins endpoint lists it.
5. Run your ingest script to place data files in `data/plugin_data/`.

The CLI runs the plugin on the next run, with no flags or environment variables.

---

## Testing Requirements

Every plugin must ship with tests. Minimum required test coverage:

```python
# tests/unit/plugins/test_frost_nights_plugin.py

def test_opts_out_when_the_profile_gives_no_cited_limit(tmp_path):
    plugin = FrostNightsPlugin(tmp_path)
    assert plugin.validate_config({"frost_nights": {"below_c": -2.0}}) is False
    assert plugin.validate_config({"frost_nights": {"below_c": -2.0, "source": "..."}}) is True

def test_refuses_a_scenario_it_has_no_data_for(tmp_path):
    plugin = FrostNightsPlugin(tmp_path)
    projection = TimeRange(START, END, scenario="ssp585", horizon_year=2060)
    with pytest.raises(FileNotFoundError, match="ssp585_2060"):
        plugin.fetch_data(REGION, projection)

def test_the_layer_names_its_period(tmp_path, write_layer):
    write_layer(tmp_path / "frost_nights_ssp245_2040.nc", 0.2)
    projection = TimeRange(START, END, scenario="ssp245", horizon_year=2040)
    layer = FrostNightsPlugin(tmp_path).fetch_data(REGION, projection)
    assert "ssp245_2040" in layer.provenance

def test_describe_is_plain_language(mock_modifier):
    text = FrostNightsPlugin(Path(".")).describe(mock_modifier)
    assert "years" in text and "modifier" not in text
```

Test what the plugin decides (opting out, refusing, naming its data), not only that values stay in range.

Run tests with:

```bash
pytest tests/unit/plugins/test_frost_nights_plugin.py -v
```

---

## Plugin Ideas (Unimplemented)

The following plugins have been identified as high-value and are open for community development.

| Plugin ID | Description | Primary Data Source | Crops | Priority |
|---|---|---|---|---|
| `frost_nights`, `heat_days` | Nights below and days above a crop's cited limits, from daily weather (see Retired plugins) | A daily weather dataset with open terms | all | High |
| `pest_disease` | Climate-driven range expansion of crop pathogens — coffee leaf rust, grapevine downy mildew, wheat blast | CABI CPC, FAO EMPRES | coffee, wine_grape, wheat | High |
| `phenology` | Flowering and harvest timing shifts from MODIS/Sentinel time series | MODIS MCD12Q2, Sentinel-2 | coffee, wine_grape | Medium |
| `groundwater` | Aquifer depletion, for irrigated runs' water supply | NASA GRACE-FO | wheat, olive | Medium |
| `wildfire_risk` | Climate-projected wildfire risk surfaces | EFFIS, FIRMS | wine_grape, olive | Low |
| `traditional_knowledge` | Integration of documented farmer observation datasets | Various NGO/academic sources | coffee, cocoa | Research |

If you are building one of these, open or comment on a GitHub issue before starting so we can coordinate.

---

## Retired plugins

Retired in December 2026 (cooperative access a little after the six), after an audit found that none had been run on real data and that the engine applied them in every phase, whatever they declared. Their code, data scripts and the profile keys only they read (`frost_threshold_c`, `precip_viable_min_mm`, `precip_optimal_min_mm`, `heat_max_threshold_c`, none of them cited) are gone; old data files left in `data/plugin_data/` register nothing.

| Plugin | What it did | Why it was retired | What a sound version needs |
|---|---|---|---|
| `frost_risk` | The year's lowest monthly mean daily minimum (CMIP6) against `frost_threshold_c`; the score's ceiling fell from 1 at the limit to 0 at 2 °C below it | A monthly mean cannot show a frost night; the limits were uncited. Coffee now scores the coldest month's nights (bio 6) from a cited table | Nights below a cited limit, counted from daily minimum temperature |
| `heat_stress` | Annual mean temperature against `heat_max_threshold_c` (30–40 °C) | An annual mean averages the heat away; tea now scores the warmest month's maximum (bio 5) against a cited limit | Days above a cited limit in the months the crop is in the ground, from daily maximum temperature |
| `drought_stress` | Annual rainfall against `precip_viable_min_mm` and `precip_optimal_min_mm` | Those were the envelope's own rainfall limits, so rainfall was scored twice | A measure the envelope does not score, such as dry spells within the season from daily rainfall, with cited limits |
| `phenology` | Growing degree days as annual mean temperature × 365, against the envelope's temperature limits × 365 | The envelope's temperature, rescaled | Heat units over the crop's own cycle, as GAEZ computes them (the GAEZ seasons of wheat, maize and cacao now do this in the envelope) |
| `pest_disease` | A coffee leaf rust index peaking at 18–22 °C and 2000 mm of rain, existential tier | The index was uncited, and as a ceiling it gave arabica's best climates (20 °C, 2000 mm) a score of 0 | A published infection model on daily or hourly weather, combined as its source supports |
| `groundwater` | GRACE-FO water storage anomaly (2018–2023) against an uncited 50 cm, for every crop | Applied to rain-fed crops, and to future periods it did not observe (it declared describe only, but the engine ignored that) | A water-supply check for irrigated runs, with a cited depletion limit |
| `cooperative_infra` | Distance to OpenStreetMap coffee facilities, decaying over an uncited 50 km, for every crop; declared prescribe-only | Of its tags, `amenity=coffee_mill` has no objects worldwide and `industrial=coffee` no points (OSM taginfo, 20 December 2026); the rest were 282 coffee roasters, mostly in cities, and 1,576 cooperative offices of any kind. A missing point on the map says little about a missing mill | A facility list whose coverage is known (for example a national registry of washing stations or cooperatives), per crop, shown as context, not scored |

Frost and heat need daily weather from an open dataset served over https. They can come back once there is one.

Land tenure, the eighth plugin, is now Prescribe context (`groundshift/core/context/land_tenure.py`), not a plugin. Its old script called an API Prindex does not document, for a 0–100 score Prindex does not publish. It now computes each country's share of insecure adults from Prindex's survey data, the way Prindex does (`scripts/ingest/download_land_tenure.py`; the method reproduces Prindex's published 23% and Madagascar 19%).

---

## Questions and Contributions

Open an issue on GitHub before beginning significant plugin work. This avoids duplication and ensures the plugin will integrate cleanly with planned core changes.

Plugin contributions are welcome from domain experts, grad students, NGO data teams, and independent researchers. You do not need to be a professional software engineer — if you know the science and can write Python, the interface is designed to be accessible.

The only non-negotiable requirement is test coverage. A plugin without tests will not be merged.
