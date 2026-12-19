from pathlib import Path

import rioxarray
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.worldclim_source import WorldClimSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Bioclim band for each climate variable (band N = WorldClim bio N).
_BIOCLIM_BAND: dict[str, int] = {
    "mean_annual_temp_c": 1,
    "warmest_month_max_temp_c": 5,
    "warmest_quarter_temp_c": 10,
    "annual_precipitation_mm": 12,
}

# Variables that do not change with climate, read from the WorldClim baseline.
_STATIC_VARIABLES = frozenset({"altitude_m"})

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


class WorldClimFutureSource(ClimateDataSource):
    """ClimateDataSource backed by WorldClim 2.1 CMIP6 downscaled bioclim projections.

    WorldClim bias-corrects and downscales each CMIP6 model onto the same 10
    arc-minute grid as its 1970–2000 baseline, so future and current scores
    line up cell for cell.

    Files keep WorldClim's names:
    future_dir/wc2.1_10m_bioc_{gcm}_{scenario}_{period}.tif, 19 bands (bio 1–19).

    time_range.scenario (e.g. "ssp245") and time_range.horizon_year (the end
    year of a 20-year period: 2040, 2060, 2080 or 2100) are required. With
    several models, the result is their mean; a cell missing in any model is
    NaN. Elevation comes from the baseline (baseline_dir), since it does not
    change with climate.
    """

    def __init__(self, future_dir: Path, baseline_dir: Path, *, gcms: list[str]) -> None:
        if not gcms:
            raise ValueError("WorldClimFutureSource needs at least one climate model (gcms).")
        self._future_dir = Path(future_dir)
        self._baseline = WorldClimSource(baseline_dir)
        self._gcms = list(gcms)

    def provenance(self) -> str:
        return describe_models(self._gcms)

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable in _STATIC_VARIABLES:
            return self._baseline.fetch(variable, region, time_range)
        if variable not in _BIOCLIM_BAND:
            known = sorted(_BIOCLIM_BAND.keys() | _STATIC_VARIABLES)
            raise UnsupportedVariableError(f"'{variable}' — known variables: {known}")

        if not time_range.scenario:
            raise ValueError("WorldClimFutureSource requires time_range.scenario (e.g. 'ssp245')")
        if not time_range.horizon_year:
            raise ValueError("WorldClimFutureSource requires time_range.horizon_year")
        per_model = [
            self._read_band(
                self.filename(gcm, time_range.scenario, time_range.horizon_year),
                _BIOCLIM_BAND[variable],
                region,
            )
            for gcm in self._gcms
        ]
        # skipna=False: a cell missing in any model stays NaN rather than
        # silently representing fewer models than were asked for.
        return xr.concat(per_model, dim="gcm").mean(dim="gcm", skipna=False)

    def filename(self, gcm: str, scenario: str, horizon_year: int) -> str:
        """WorldClim's file name for one model, scenario and period."""
        return f"wc2.1_10m_bioc_{gcm}_{scenario}_{period_label(horizon_year)}.tif"

    def _read_band(self, filename: str, band: int, region: BoundingBox) -> xr.DataArray:
        path = self._future_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"WorldClim CMIP6 file not found: {path}\n"
                "Run: python scripts/ingest/download_worldclim_future.py"
            )
        da = rioxarray.open_rasterio(path, masked=True).sel(band=band, drop=True)
        return da.rio.clip_box(
            minx=region.min_lon,
            miny=region.min_lat,
            maxx=region.max_lon,
            maxy=region.max_lat,
        )
