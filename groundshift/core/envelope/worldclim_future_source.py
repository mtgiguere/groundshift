"""Projected climate: WorldClim 2.1's CMIP6 downscaled monthly projections.

Predict and Prescribe read it, for an SSP scenario and a 20-year period. Each
variable is computed from each model's months with the baseline's calculators,
then averaged across the models. Altitude comes from the baseline; relative
humidity and Penman-Monteith's radiation and wind, which the projections do not
carry, are held at WorldClim's 1970-2000 normals.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rioxarray
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.et0 import REFERENCE_ET0, Et0Method
from groundshift.core.envelope.humidity import HELD_VARIABLES, WorldClimHumiditySource
from groundshift.core.envelope.monthly import (
    BIOCLIM,
    Calculator,
    MonthlyClimate,
    MonthlyClimateProvider,
)
from groundshift.core.envelope.monthly_source import (
    STATIC_VARIABLES,
    MonthlyClimateSource,
    derived_definitions,
)
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

_MONTHLY_VARIABLES = ("tmin", "tmax", "prec")

# How outputs name this data, so every projection says what drove it.
DATASET = "WorldClim 2.1 CMIP6 downscaled projections"

# Default climate models: four of the five ISIMIP3b CMIP6 models FAO GAEZ v5
# uses, plus MIROC6 in place of GFDL-ESM4, for which WorldClim publishes no
# usable files. MIROC6 has about the same climate sensitivity (~2.6 °C), so the
# set stays balanced rather than tilting warm. Users can choose their own.
DEFAULT_GCMS: list[str] = [
    "IPSL-CM6A-LR",
    "MIROC6",
    "MPI-ESM1-2-HR",
    "MRI-ESM2-0",
    "UKESM1-0-LL",
]

# WorldClim publishes 20-year periods; horizon_year is the period's end year.
_PERIODS: dict[int, str] = {
    2040: "2021-2040",
    2060: "2041-2060",
    2080: "2061-2080",
    2100: "2081-2100",
}


def period_label(horizon_year: int) -> str:
    """The 20-year WorldClim period a horizon year stands for, e.g. 2040 → "2021-2040"."""
    if horizon_year not in _PERIODS:
        raise ValueError(
            f"horizon_year {horizon_year} is not a WorldClim period end year; "
            "use 2040, 2060, 2080, 2100."
        )
    return _PERIODS[horizon_year]


def describe_models(gcms: list[str]) -> str:
    """The dataset and climate models behind a projection, for every output."""
    if len(gcms) == 1:
        return f"{DATASET}, 1 model: {gcms[0]}"
    return f"{DATASET}, mean of {len(gcms)} models: {', '.join(gcms)}"


class WorldClimCMIP6Provider(MonthlyClimateProvider):
    """One CMIP6 model's monthly projections, as downscaled by WorldClim 2.1.

    Files keep WorldClim's names:
    future_dir/wc2.1_10m_{tmin|tmax|prec}_{gcm}_{scenario}_{period}.tif,
    12 bands (band N = month N). time_range.scenario and
    time_range.horizon_year choose the file.
    """

    def __init__(self, future_dir: Path, gcm: str) -> None:
        self._future_dir = Path(future_dir)
        self._gcm = gcm

    def provenance(self) -> str:
        return f"{DATASET}, 1 model: {self._gcm}"

    def filenames(self, scenario: str, horizon_year: int) -> list[str]:
        """WorldClim's tmin, tmax and prec file names for this scenario and period."""
        period = period_label(horizon_year)
        return [
            f"wc2.1_10m_{variable}_{self._gcm}_{scenario}_{period}.tif"
            for variable in _MONTHLY_VARIABLES
        ]

    def monthly(self, region: BoundingBox, time_range: TimeRange) -> MonthlyClimate:
        if not time_range or not time_range.scenario:
            raise ValueError("WorldClimFutureSource requires time_range.scenario (e.g. 'ssp245')")
        if not time_range.horizon_year:
            raise ValueError("WorldClimFutureSource requires time_range.horizon_year")
        names = self.filenames(time_range.scenario, time_range.horizon_year)
        tmin, tmax, prec = (self._read(name, region) for name in names)
        return MonthlyClimate(tmin=tmin, tmax=tmax, prec=prec)

    def _read(self, filename: str, region: BoundingBox) -> xr.DataArray:
        path = self._future_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"WorldClim CMIP6 file not found: {path}\n"
                "Run: python scripts/ingest/download_worldclim_future.py"
            )
        with rioxarray.open_rasterio(path, masked=True) as da:
            clipped = da.rio.clip_box(
                minx=region.min_lon,
                miny=region.min_lat,
                maxx=region.max_lon,
                maxy=region.max_lat,
            )
            months = clipped.rename(band="month").assign_coords(month=np.arange(1, 13))
            return months.astype("float64").load()


class WorldClimFutureSource(ClimateDataSource):
    """ClimateDataSource backed by WorldClim 2.1 CMIP6 downscaled monthly projections.

    WorldClim bias-corrects and downscales each CMIP6 model onto the same 10
    arc-minute grid as its baseline, so future and current scores line up
    cell for cell. Variables are computed from each model's months with the
    same calculators as the baseline (core/envelope/monthly.py), then
    averaged across models; this reproduces WorldClim's own future bioclim
    layers to within their 0.1 rounding.

    Computing per model before averaging matters for variables such as the
    warmest quarter: averaging the months first would blend models whose
    seasons differ into a climate none of them projects.

    time_range.scenario (e.g. "ssp245") and time_range.horizon_year (the end
    year of a 20-year period: 2040, 2060, 2080 or 2100) are required, or
    ValueError is raised. A cell missing in any model is NaN. Elevation comes
    from the baseline (baseline_dir), since it does not change with climate.
    So does relative humidity, which the projections do not carry: the
    baseline normals' values are held for every period
    (core/envelope/humidity.py), and the provenance says so. `et0` is the run's
    ET0 method, the baseline's: each model's months carry their ET0 from their
    own temperatures (Penman-Monteith's other inputs held at the baseline
    normals, core/envelope/et0.py).
    """

    def __init__(
        self,
        future_dir: Path,
        baseline_dir: Path,
        *,
        gcms: list[str],
        calculators: dict[str, Calculator] | None = None,
        et0: Et0Method | None = None,
    ) -> None:
        if not gcms:
            raise ValueError("WorldClimFutureSource needs at least one climate model (gcms).")
        self._future_dir = Path(future_dir)
        self._gcms = list(gcms)
        self._providers = {gcm: WorldClimCMIP6Provider(future_dir, gcm) for gcm in self._gcms}
        self._calculators = dict(BIOCLIM if calculators is None else calculators)
        self._et0 = et0
        self._models = {
            gcm: MonthlyClimateSource(p, calculators=self._calculators, et0=et0)
            for gcm, p in self._providers.items()
        }
        self._elevation = WorldClimElevationSource(baseline_dir)
        self._humidity = WorldClimHumiditySource(baseline_dir)

    def provenance(self) -> str:
        return self._provenance(None)

    def provenance_for(self, variables: list[str]) -> str:
        return self._provenance(list(variables))

    def _provenance(self, only: list[str] | None) -> str:
        text = describe_models(self._gcms) + derived_definitions(self._calculators, only)
        if only is None or "altitude_m" in only:
            text += f"; altitude from {self._elevation.provenance()}"
        if only is None or set(only) & set(HELD_VARIABLES):
            text += f"; {self._humidity.provenance()}"
        if self._et0 is not None and (only is None or REFERENCE_ET0 in only):
            text += f"; {self._et0.provenance()}"
        return text

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable in STATIC_VARIABLES:
            return self._elevation.fetch(variable, region, time_range)
        if variable in HELD_VARIABLES:
            return self._humidity.fetch(variable, region, time_range)
        if variable not in self._calculators:
            known = sorted(self._calculators.keys() | STATIC_VARIABLES | set(HELD_VARIABLES))
            raise UnsupportedVariableError(f"'{variable}' — known variables: {known}")
        per_model = self._each_model(lambda model: model.fetch(variable, region, time_range))
        # skipna=False: a cell missing in any model stays NaN rather than
        # silently representing fewer models than were asked for.
        return xr.concat(per_model, dim="gcm").mean(dim="gcm", skipna=False)

    def compute(
        self, calculator: Calculator, region: BoundingBox, time_range: TimeRange
    ) -> xr.DataArray:
        # Per model, then averaged, as for named variables.
        per_model = self._each_model(lambda model: model.compute(calculator, region, time_range))
        return xr.concat(per_model, dim="gcm").mean(dim="gcm", skipna=False)

    def _each_model(self, work) -> list:
        """work(model) for every model at once, in threads, returned in model order.

        The models are independent and numpy releases the interpreter while it
        computes, so they share the cores; the average is taken in the same order
        as one at a time, so the result is the same to the last bit."""
        with ThreadPoolExecutor(len(self._models), thread_name_prefix="gcm") as pool:
            return list(pool.map(work, self._models.values()))

    def filenames(self, gcm: str, scenario: str, horizon_year: int) -> list[str]:
        """WorldClim's file names for one model, scenario and period."""
        return WorldClimCMIP6Provider(self._future_dir, gcm).filenames(scenario, horizon_year)
