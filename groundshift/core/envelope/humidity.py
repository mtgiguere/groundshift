"""Relative humidity for GAEZ's humidity limits, held at WorldClim's 1970-2000 normals.

GAEZ v4 limits some tropical perennials, cocoa among them, by relative humidity
(FAO & IIASA 2021, GAEZ v4 Model Documentation, doi:10.4060/cb4744en, Ch. 4,
"Diurnal temperature range and relative humidity conditions"; Appendix 4-3):
RHavg, "Average annual relative humidity", and RHmin, "Minimum mean monthly
relative humidity". GAEZ interpolates humidity from CRU TS 3.21 (Table 2-1).

1. A month's mean relative humidity is its vapour pressure over its mean
   saturation vapour pressure: RH = ea / es, es = (e°(Tmax) + e°(Tmin)) / 2,
   e°(T) = 0.6108 exp(17.27 T / (T + 237.3)) kPa (FAO-56, Allen et al. 1998,
   Eqs. 11, 12 and 19). FAO-56 warns that e° at the mean temperature
   underestimates es, which would make RH run high. A month above 1 (vapour
   pressure and temperature are interpolated separately) is taken as 1.
2. RHavg is the mean of the twelve months; RHmin is the lowest month.
3. Held: WorldClim 2.1 publishes vapour pressure only as 1970-2000 normals; its
   historical monthly weather and its CMIP6 projections carry no humidity. Every
   period is therefore scored on the normals' relative humidity, and says so.
   Relative humidity is held, not vapour pressure: holding vapour pressure while
   the air warms would lower relative humidity by the warming alone (e° rises
   about 6% per °C at 25 °C).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# The variables a profile names for GAEZ's RHavg and RHmin, fractions 0-1.
RH_ANNUAL = "relative_humidity_fraction"
RH_LOWEST_MONTH = "relative_humidity_lowest_month_fraction"
HELD_VARIABLES = (RH_ANNUAL, RH_LOWEST_MONTH)


def saturation_vapour_pressure(t_c):
    """e°(T), kPa, for T in °C (FAO-56 Eq. 11)."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def monthly_relative_humidity(
    vapr_kpa: xr.DataArray, tmin_c: xr.DataArray, tmax_c: xr.DataArray
) -> xr.DataArray:
    """Each month's mean relative humidity (0-1) from its vapour pressure and its
    minimum and maximum temperature (FAO-56 Eqs. 11, 12 and 19); vapour pressure
    in kPa, temperatures in °C. Above 1 is taken as 1 (see the module's note)."""
    es = (saturation_vapour_pressure(tmax_c) + saturation_vapour_pressure(tmin_c)) / 2
    return (vapr_kpa / es).clip(max=1.0)


def held_humidity(variable: str, monthly_rh: xr.DataArray) -> xr.DataArray:
    """RHavg or RHmin from twelve months of mean relative humidity.

    A missing month makes the cell missing. Raises UnsupportedVariableError for any
    other variable.
    """
    if variable == RH_ANNUAL:
        return monthly_rh.mean("month", skipna=False)
    if variable == RH_LOWEST_MONTH:
        return monthly_rh.min("month", skipna=False)
    raise UnsupportedVariableError(
        f"'{variable}' — relative humidity serves {', '.join(HELD_VARIABLES)}"
    )


class WorldClimHumiditySource(ClimateDataSource):
    """RHavg and RHmin from WorldClim 2.1's 1970-2000 normals: vapour pressure,
    and minimum and maximum temperature. Files base_dir/wc2.1_{resolution}_
    {vapr|tmin|tmax}_{01..12}.tif, from scripts/ingest/download_worldclim.py.
    The same values serve every period (held; see the module's note)."""

    def __init__(self, base_dir: Path, resolution: str = "10m") -> None:
        self._normals = WorldClimNormalsProvider(base_dir, resolution)
        self._resolution = resolution
        self._cached: tuple[tuple, xr.DataArray] | None = None
        self._lock = threading.Lock()  # the climate models ask from their own threads

    def provenance(self) -> str:
        return (
            "relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum "
            f"temperature, 1970-2000 normals ({self._resolution}), by FAO-56 Eqs. 11, 12 and "
            "19 (Allen et al. 1998), held for every period: WorldClim's historical weather "
            "and projections carry no humidity"
        )

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable not in HELD_VARIABLES:
            raise UnsupportedVariableError(
                f"'{variable}' — WorldClim humidity serves {', '.join(HELD_VARIABLES)}"
            )
        return held_humidity(variable, self.monthly(region))

    def monthly(self, region: BoundingBox) -> xr.DataArray:
        """Each month's mean relative humidity, 0-1, over the region."""
        # RHavg, RHmin and Penman-Monteith's humidity come from the same 36 grids:
        # each instance reads them once per region (et0.py's Penman-Monteith data
        # keeps an instance of its own).
        key = (region.min_lon, region.min_lat, region.max_lon, region.max_lat)
        with self._lock:
            if self._cached is None or self._cached[0] != key:
                vapr, tmin, tmax = (self._normals.read(v, region) for v in ("vapr", "tmin", "tmax"))
                self._cached = (key, monthly_relative_humidity(vapr, tmin, tmax))
            return self._cached[1]
