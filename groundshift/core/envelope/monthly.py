"""Climate variables computed from monthly climate, whatever dataset it comes from.

A provider (WorldClim normals, a recent period, a projection, an organisation's
own data) supplies 12 months of minimum and maximum temperature and rainfall;
the calculators here turn them into the variables crop profiles score. The
bioclim definitions reproduce WorldClim's published layers exactly, checked on
every 10′ land cell: mean temperature is the mean of (tmin + tmax) / 2, and a
quarter is any three consecutive months, wrapping from December to January.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


@dataclass(frozen=True)
class MonthlyClimate:
    """Monthly minimum and maximum temperature (°C) and precipitation (mm).

    Each is a DataArray with a 12-step "month" dimension plus y/x. et0, the
    monthly reference evapotranspiration totals (mm), is attached by the source
    with the run's method (core/envelope/et0.py); a climate built by hand has none.
    """

    tmin: xr.DataArray
    tmax: xr.DataArray
    prec: xr.DataArray
    et0: xr.DataArray | None = None

    def __post_init__(self) -> None:
        for name in ("tmin", "tmax", "prec", "et0"):
            value = getattr(self, name)
            if value is not None and value.sizes.get("month") != 12:
                raise ValueError(f"MonthlyClimate.{name} must have 12 months.")

    def with_et0(self, et0: xr.DataArray) -> "MonthlyClimate":
        """The same climate carrying these monthly ET0 totals."""
        return replace(self, et0=et0)

    @property
    def tavg(self) -> xr.DataArray:
        """Monthly mean temperature (°C), (tmin + tmax) / 2, as bioclim defines it."""
        return (self.tmin + self.tmax) / 2


class MonthlyClimateProvider(ABC):
    """Where monthly climate comes from: one dataset and its period.

    A baseline provider has one fixed period and ignores time_range; a
    projection provider reads its scenario and horizon from it.
    """

    @abstractmethod
    def monthly(self, region: BoundingBox, time_range: TimeRange) -> MonthlyClimate:
        """Return the 12 monthly grids over the region."""

    @abstractmethod
    def provenance(self) -> str:
        """Name the dataset, period and resolution, for every output."""


@dataclass(frozen=True)
class Calculator:
    """One climate variable: how it is computed, that definition in words, and
    any known weakness of the method, printed with results that score it."""

    compute: Callable[[MonthlyClimate], xr.DataArray]
    definition: str
    caveat: str = ""


def _warmest_quarter(climate: MonthlyClimate) -> xr.DataArray:
    tavg = climate.tavg
    # January and February again after December, so the 12 three-month windows
    # include November-January and December-February; the first two windows,
    # short of three months, are dropped.
    wrapped = xr.concat([tavg, tavg.isel(month=[0, 1])], dim="month")
    quarters = wrapped.rolling(month=3).mean().isel(month=slice(2, None))
    return quarters.max("month", skipna=False)


_NORTH_SEASON = [4, 5, 6, 7, 8, 9, 10]
_SOUTH_SEASON = [10, 11, 12, 1, 2, 3, 4]


def growing_season_temp(climate: MonthlyClimate) -> xr.DataArray:
    """Mean of (tmin + tmax) / 2 over April-October north of the equator,
    October-April south of it (Jones 2006, as used in Jones 2010 on WorldClim).
    Each cell's hemisphere is its y coordinate."""
    tavg = climate.tavg
    north = tavg.sel(month=_NORTH_SEASON).mean("month", skipna=False)
    south = tavg.sel(month=_SOUTH_SEASON).mean("month", skipna=False)
    return xr.where(tavg["y"] >= 0, north, south).transpose(*north.dims)


# Days in each month, January first (a 365-day year).
_DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype="float64")


def frost_index(climate: MonthlyClimate) -> xr.DataArray:
    """Nelson and Outcalt's (1987) air frost index, as GAEZ v4 computes it to
    class permafrost zones (Ch. 3): FI = DDF^0.5 / (DDF^0.5 + DDT^0.5), with DDF
    and DDT the degree-days of the months at or below and above 0 °C."""
    tavg = climate.tavg
    days = xr.DataArray(_DAYS_IN_MONTH, dims="month")
    thawing = (tavg.clip(min=0.0) * days).sum("month", skipna=False)
    freezing = ((-tavg).clip(min=0.0) * days).sum("month", skipna=False)
    return np.sqrt(freezing) / (np.sqrt(freezing) + np.sqrt(thawing))


BIOCLIM: dict[str, Calculator] = {
    "mean_annual_temp_c": Calculator(
        lambda c: c.tavg.mean("month", skipna=False),
        "bio 1: mean of the monthly (tmin + tmax) / 2",
    ),
    "warmest_month_max_temp_c": Calculator(
        lambda c: c.tmax.max("month", skipna=False),
        "bio 5: highest monthly maximum temperature",
    ),
    "coldest_month_min_temp_c": Calculator(
        lambda c: c.tmin.min("month", skipna=False),
        "bio 6: lowest monthly minimum temperature",
    ),
    "warmest_quarter_temp_c": Calculator(
        _warmest_quarter,
        "bio 10: mean (tmin + tmax) / 2 of the warmest three consecutive months, "
        "wrapping December to January",
    ),
    "annual_precipitation_mm": Calculator(
        lambda c: c.prec.sum("month", skipna=False),
        "bio 12: sum of monthly precipitation",
    ),
}
