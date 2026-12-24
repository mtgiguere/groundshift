"""ERA5 reanalysis as a climate source: recent observed climate (Describe, --source era5).

Three variables only (mean annual temperature, annual precipitation, altitude)
and no monthly climate, so profiles that score seasons or derived variables
(dry months) need a WorldClim or manifest baseline. The averaging period is
chosen at download and read back from the files, never assumed.
"""

from pathlib import Path

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Maps Groundshift variable names to the pre-processed ERA5 NetCDF filenames.
# Files are produced by scripts/ingest/download_era5.py, which handles unit
# conversion (K→°C for temperature, m/day→mm/year for precipitation, surface
# geopotential→m for altitude) before saving.
_VARIABLE_MAP: dict[str, str] = {
    "mean_annual_temp_c": "era5_mean_annual_temp_c.nc",
    "annual_precipitation_mm": "era5_annual_precipitation_mm.nc",
    "altitude_m": "era5_altitude_m.nc",
}


# Written by scripts/ingest/download_era5.py: the years averaged, e.g. "2015-2024".
_PERIOD_ATTR = "groundshift_period"


class ERA5Source(ClimateDataSource):
    """ClimateDataSource backed by pre-processed ERA5 reanalysis NetCDF files.

    Files are expected at base_dir/era5_<variable>.nc, produced by the ERA5 ingest
    script. time_range is accepted but not used for selection — the files already
    represent the desired period average.

    ERA5 NetCDF coordinates (latitude/longitude) are renamed to y/x on output
    so all pipeline components receive consistent coordinate names regardless
    of which ClimateDataSource is active. Longitudes from 0 to 360 degrees east,
    as a global download gives them, are read as -180 to 180.
    """

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)

    def provenance(self) -> str:
        # The averaging period is chosen at download time and recorded in the
        # files (download_era5.py); read it rather than assume a default.
        path = self._base_dir / _VARIABLE_MAP["mean_annual_temp_c"]
        period = None
        if path.exists():
            with xr.open_dataset(path) as ds:
                period = ds[list(ds.data_vars)[0]].attrs.get(_PERIOD_ATTR)
        if period is None:
            return "ERA5 reanalysis, period not recorded (re-run download_era5.py)"
        return f"ERA5 reanalysis, {period} average"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable not in _VARIABLE_MAP:
            raise UnsupportedVariableError(
                f"'{variable}' — known variables: {sorted(_VARIABLE_MAP)}"
            )

        path = self._base_dir / _VARIABLE_MAP[variable]
        if not path.exists():
            raise FileNotFoundError(f"ERA5 file not found: {path}")

        with xr.open_dataset(path) as ds:
            da = ds[list(ds.data_vars)[0]]

            # Normalize ERA5 coordinate names to the pipeline convention.
            if "latitude" in da.coords:
                da = da.rename({"latitude": "y", "longitude": "x"})

            # A global ERA5 download runs 0 to 360 degrees east: read it as -180 to
            # 180, as every box is given, or a box in the west selects nothing.
            if float(da.x.max()) > 180.0:
                da = da.assign_coords(x=((da.x + 180.0) % 360.0) - 180.0).sortby("x")
            # Chosen by comparing coordinates, so latitude may run either way.
            x, y = da.x.values, da.y.values
            return da.isel(
                x=np.flatnonzero((x >= region.min_lon) & (x <= region.max_lon)),
                y=np.flatnonzero((y >= region.min_lat) & (y <= region.max_lat)),
            ).load()
