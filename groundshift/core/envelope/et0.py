"""Reference evapotranspiration (ET0): one method for a run, for everything that uses it.

ET0 is the evaporative demand of FAO-56's reference grass (Allen et al. 1998,
Irrigation and Drainage Paper 56). Dry months, the crop water balances, the
reference balance that gives the growing period and the agro-climatic wetness
indicator, and the snow balance all read it, so a run computes it once, by the
method climate_variables.yaml states (calculators.load_et0):

- penman_monteith (the default): FAO-56 Eq. 6, the method FAO-56 recommends and
  GAEZ v4 uses ("GAEZ calculates ETo ... according to the Penman-Monteith
  equation", FAO & IIASA 2021, Ch. 3 and Appendix 3-1). It needs solar
  radiation, wind and humidity as well as temperature. WorldClim 2.1 publishes
  them only as 1970-2000 normals: its historical weather and CMIP6 projections
  carry temperature and rainfall alone. So radiation, wind and relative
  humidity are held at the normals for every period, with each period's own
  temperatures (WorldClimPenmanMonteithData), and every output says a change in
  them is not seen. Relative humidity is held, not vapour pressure, as for
  GAEZ's humidity limits (core/envelope/humidity.py): ea = RH x es of the
  period's temperatures (Eqs. 11, 12, 19), which over 1970-2000 is the normals'
  vapour pressure itself.
- hargreaves: FAO-56 Eq. 52, from temperature and extraterrestrial radiation
  alone. FAO-56 offers it where radiation, humidity or wind are missing and
  warns it tends to run high in humid climates and low in windy ones;
  scripts/check_et0.py measures by how much (_HARGREAVES_CAVEAT, below).

Each month's ET0 is its rate on the 15th times its days, as FAO-56's Annex 2
tables give monthly values. Extraterrestrial radiation is Eqs. 21-25 on the
15th (FAO-56: less than 1% from the month's average "for all latitudes during
non-frozen periods"); it also notes
the equations have limited validity in winter beyond 55° latitude. Penman-
Monteith's soil heat flux is Eq. 43, from the months either side. Where the sun
does not rise (Ra = 0, beyond the polar circles in midwinter) Rs/Rso in Eq. 39
is undefined; ET0 there is 0, as Hargreaves gives: the only demand left is the
wind's on near-saturated air at -20 °C and below, a few mm a month at most.
Both methods are floored at 0.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from groundshift.core.envelope.humidity import WorldClimHumiditySource, saturation_vapour_pressure
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.core.grid import require_same_grid
from groundshift.models.bounding_box import BoundingBox

# The days of each month in a 365-day year, and the day of the year (1-365, as
# FAO-56's J) of each month's 15th.
DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MID_MONTH_DAY = tuple(int(sum(DAYS_IN_MONTH[:i])) + 15 for i in range(12))

_SOLAR_CONSTANT = 0.0820  # MJ m-2 min-1 (FAO-56)
MJ_TO_MM = 0.408  # FAO-56 Eq. 20: equivalent evaporation
_STEFAN_BOLTZMANN = 4.903e-9  # MJ K-4 m-2 day-1 (FAO-56)
# FAO-56's reference crop is grass 0.12 m tall: wind measured below it is not wind over it.
_REFERENCE_GRASS_M = 0.12

# Names a profile's use of ET0 among the variables it scores, so its
# provenance names the method and data (climate_envelope.scored_variables).
REFERENCE_ET0 = "reference_et0"


# --- Equations ----------------------------------------------------------------


def extraterrestrial_radiation(latitude_deg, day_of_year):
    """Daily extraterrestrial radiation, MJ m-2 day-1 (FAO-56 Eqs. 21-25).

    Latitude in degrees, positive north. Works on scalars and arrays.
    """
    phi = np.radians(latitude_deg)
    angle = 2 * np.pi * day_of_year / 365
    dr = 1 + 0.033 * np.cos(angle)  # Eq. 23
    delta = 0.409 * np.sin(angle - 1.39)  # Eq. 24
    # Eq. 25. Beyond the polar circles the argument leaves [-1, 1]: the sun
    # never rises (sunset angle 0) or never sets (sunset angle pi).
    omega = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (
        24
        * 60
        / np.pi
        * _SOLAR_CONSTANT
        * dr
        * (omega * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(omega))
    )


def hargreaves_et0(tmin, tmax, ra_mm):
    """Reference evapotranspiration, mm/day (FAO-56 Eq. 52).

    Temperatures in °C; Ra in mm/day of equivalent evaporation. Floored at zero:
    below a mean of -17.8 °C the equation turns negative, where there is no demand
    to speak of.
    """
    tmean = (tmin + tmax) / 2
    return np.maximum(0.0023 * (tmean + 17.8) * np.sqrt(tmax - tmin) * ra_mm, 0.0)


def psychrometric_constant(elevation_m):
    """The psychrometric constant, kPa °C-1, at an elevation in m (FAO-56 Eqs. 7 and 8)."""
    pressure = 101.3 * ((293 - 0.0065 * elevation_m) / 293) ** 5.26
    return 0.665e-3 * pressure


def wind_at_2m(speed, height_m):
    """Wind speed measured at height_m, converted to 2 m (FAO-56 Eq. 47).

    Eq. 47 at 2 m itself gives a factor of 1.0002, not 1: a 2 m reading is
    returned as it is."""
    if height_m == 2:
        return speed
    return speed * 4.87 / np.log(67.8 * height_m - 5.42)


def soil_heat_flux(tmean: xr.DataArray) -> xr.DataArray:
    """Monthly soil heat flux, MJ m-2 day-1, from the months either side
    (FAO-56 Eq. 43); a climatology's year wraps around."""
    after = tmean.roll(month=-1, roll_coords=False)
    before = tmean.roll(month=1, roll_coords=False)
    return 0.07 * (after - before)


def clear_sky_radiation(ra, elevation_m):
    """Clear-sky solar radiation, MJ m-2 day-1 (FAO-56 Eq. 37)."""
    return (0.75 + 2e-5 * elevation_m) * ra


def penman_monteith_et0(tmin, tmax, rs, u2, ea, elevation_m, ra, g):
    """Reference evapotranspiration, mm/day (FAO-56 Eq. 6).

    Temperatures in °C; radiation (rs, ra) and soil heat flux (g) in MJ m-2
    day-1; ea in kPa; u2 in m/s at 2 m; elevation in m. Net radiation
    follows Eqs. 37-40; where the sun never rises the clear-sky ratio is
    undefined and so is the result (NaN). Not floored: a dark, cold month can
    give a negative rate.
    """
    tmean = (tmin + tmax) / 2
    es = (saturation_vapour_pressure(tmax) + saturation_vapour_pressure(tmin)) / 2  # Eq. 12
    delta = 4098 * saturation_vapour_pressure(tmean) / (tmean + 237.3) ** 2  # Eq. 13
    gamma = psychrometric_constant(elevation_m)
    rso = clear_sky_radiation(ra, elevation_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        cloudiness = np.minimum(rs / rso, 1.0)
    rns = (1 - 0.23) * rs  # Eq. 38
    t4 = ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
    rnl = _STEFAN_BOLTZMANN * t4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * cloudiness - 0.35)  # 39
    rn = rns - rnl  # Eq. 40
    radiation = 0.408 * delta * (rn - g)
    aerodynamic = gamma * 900 / (tmean + 273) * u2 * (es - ea)
    return (radiation + aerodynamic) / (delta + gamma * (1 + 0.34 * u2))


def _month_values(values, like: xr.DataArray) -> xr.DataArray:
    """Twelve values, one a month, on `like`'s month coordinate (to broadcast over y, x)."""
    return xr.DataArray(list(values), dims="month", coords={"month": like["month"]})


def hargreaves_monthly(climate: MonthlyClimate) -> xr.DataArray:
    """Monthly Hargreaves ET0 totals, mm. Each cell's latitude is its y coordinate."""
    day = _month_values(MID_MONTH_DAY, climate.tmin)
    ra_mm = MJ_TO_MM * extraterrestrial_radiation(climate.tmin["y"], day)
    return hargreaves_et0(climate.tmin, climate.tmax, ra_mm) * _month_values(
        DAYS_IN_MONTH, climate.tmin
    )


@dataclass(frozen=True)
class PenmanMonteithInputs:
    """What Penman-Monteith needs beyond temperature, on the climate's grid.

    radiation: solar radiation, MJ m-2 day-1, 12 months; wind_2m: wind speed at
    2 m, m/s, 12 months; relative_humidity: mean relative humidity, 0-1, 12
    months; elevation: m.
    """

    radiation: xr.DataArray
    wind_2m: xr.DataArray
    relative_humidity: xr.DataArray
    elevation: xr.DataArray


def penman_monteith_monthly(climate: MonthlyClimate, inputs: PenmanMonteithInputs) -> xr.DataArray:
    """Monthly Penman-Monteith ET0 totals, mm, with the climate's own temperatures
    and the inputs' relative humidity (ea = RH x es, Eqs. 11, 12, 19)."""
    day = _month_values(MID_MONTH_DAY, climate.tmin)
    ra = extraterrestrial_radiation(climate.tmin["y"], day)
    es = (saturation_vapour_pressure(climate.tmax) + saturation_vapour_pressure(climate.tmin)) / 2
    rate = penman_monteith_et0(
        tmin=climate.tmin,
        tmax=climate.tmax,
        rs=inputs.radiation,
        u2=inputs.wind_2m,
        ea=inputs.relative_humidity * es,
        elevation_m=inputs.elevation,
        ra=ra,
        g=soil_heat_flux(climate.tavg),
    )
    known = (
        climate.tmin.notnull()
        & climate.tmax.notnull()
        & inputs.radiation.notnull()
        & inputs.wind_2m.notnull()
        & inputs.relative_humidity.notnull()
        & inputs.elevation.notnull()
    )
    # No sun, no demand (see the module's note); then floored at 0, as Hargreaves.
    rate = xr.where(ra > 0, np.maximum(rate, 0.0), 0.0).where(known)
    return (rate * _month_values(DAYS_IN_MONTH, climate.tmin)).transpose(*climate.tmin.dims)


def reference_et0(climate: MonthlyClimate) -> xr.DataArray:
    """The climate's monthly ET0 totals, mm, as its source computed them.

    Raises ValueError if the source was built without an ET0 method.
    """
    if climate.et0 is None:
        raise ValueError(
            "This climate carries no ET0: its source was built without the run's ET0 method "
            "(climate_variables.yaml, et0). Build the source with et0=..."
        )
    return climate.et0


# --- Methods --------------------------------------------------------------------

_MONTHS = "each month its rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25)"


class Et0Method(ABC):
    """How a source computes each climate's ET0, and what it says it used."""

    @abstractmethod
    def monthly(self, climate: MonthlyClimate, region: BoundingBox) -> xr.DataArray:
        """Monthly ET0 totals, mm, on the climate's grid."""

    @abstractmethod
    def provenance(self) -> str:
        """The method and any data beyond the climate, for every output."""


class Hargreaves(Et0Method):
    """FAO-56 Hargreaves (Eq. 52), from each period's own temperatures alone."""

    def monthly(self, climate: MonthlyClimate, region: BoundingBox) -> xr.DataArray:
        return hargreaves_monthly(climate)

    def provenance(self) -> str:
        return f"ET0 by Hargreaves (FAO-56 Eq. 52), from each period's temperatures, {_MONTHS}"


class PenmanMonteithData(ABC):
    """Radiation, wind and humidity for Penman-Monteith, from one dataset."""

    @abstractmethod
    def read(self, region: BoundingBox) -> PenmanMonteithInputs:
        """The inputs over the region, on the grid of the climate they serve."""

    @abstractmethod
    def provenance(self) -> str:
        """The dataset, its period, and how its values are used."""


class PenmanMonteith(Et0Method):
    """FAO-56 Penman-Monteith (Eq. 6): each period's own temperatures, with radiation,
    wind and humidity from its data, which must be on the climate's grid."""

    def __init__(self, data: PenmanMonteithData) -> None:
        self._data = data

    def monthly(self, climate: MonthlyClimate, region: BoundingBox) -> xr.DataArray:
        inputs = self._data.read(region)
        require_same_grid(
            climate.tmin,
            inputs.radiation,
            inputs.wind_2m,
            inputs.relative_humidity,
            inputs.elevation,
            what="The climate and its Penman-Monteith inputs",
        )
        return penman_monteith_monthly(climate, inputs)

    def provenance(self) -> str:
        return (
            "ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux "
            f"Eq. 43), {_MONTHS}, {self._data.provenance()}"
        )


class WorldClimPenmanMonteithData(PenmanMonteithData):
    """Solar radiation, wind and relative humidity from WorldClim 2.1's 1970-2000
    normals, held for every period (see the module's note).

    Files base_dir/wc2.1_{resolution}_{srad|wind|vapr|tmin|tmax}_{01..12}.tif and
    wc2.1_{resolution}_elev.tif, from scripts/ingest/download_worldclim.py. srad
    is kJ m-2 day-1; wind, m/s, is read as measured at wind_height_m and
    converted to 2 m by FAO-56 Eq. 47: WorldClim (Fick and Hijmans 2017) does not
    state the height, so it is a setting (climate_variables.yaml).
    """

    def __init__(self, base_dir: Path, wind_height_m: float, resolution: str = "10m") -> None:
        self._normals = WorldClimNormalsProvider(base_dir, resolution)
        self._humidity = WorldClimHumiditySource(base_dir, resolution)
        self._elevation = WorldClimElevationSource(base_dir, resolution)
        self._wind_height_m = wind_height_m
        self._resolution = resolution
        self._cached: tuple[tuple, PenmanMonteithInputs] | None = None
        self._lock = threading.Lock()  # the climate models ask from their own threads

    def provenance(self) -> str:
        return (
            f"with solar radiation, wind (read as measured at {self._wind_height_m:g} m, "
            "converted to 2 m by Eq. 47) and relative humidity (Eqs. 11, 12, 19) from "
            f"WorldClim 2.1 1970-2000 normals ({self._resolution}), held for every period "
            "with each period's own temperatures: WorldClim's historical weather and "
            "projections carry none of them"
        )

    def read(self, region: BoundingBox) -> PenmanMonteithInputs:
        # Held inputs serve every period and climate model: read once per region.
        key = (region.min_lon, region.min_lat, region.max_lon, region.max_lat)
        with self._lock:
            if self._cached is None or self._cached[0] != key:
                inputs = PenmanMonteithInputs(
                    radiation=self._normals.read("srad", region) / 1000.0,  # kJ to MJ
                    wind_2m=wind_at_2m(self._normals.read("wind", region), self._wind_height_m),
                    relative_humidity=self._humidity.monthly(region),
                    elevation=self._elevation.fetch("altitude_m", region, None),
                )
                self._cached = (key, inputs)
            return self._cached[1]


# --- The run's setting ------------------------------------------------------------

_METHODS = ("penman_monteith", "hargreaves")
# The keys each method's et0 block may hold.
_OPTIONS = {"penman_monteith": {"method", "wind_height_m"}, "hargreaves": {"method"}}

# The figures are measured by scripts/check_et0.py and rerun by
# tests/integration/test_et0_check_real_data.py, which fails if they drift.
_HARGREAVES_CAVEAT = (
    "evaporation estimated from temperature only (Hargreaves), which FAO-56 says "
    "tends to run high in humid climates and low in windy ones. Checked against "
    "FAO-56 Penman-Monteith on WorldClim 1970-2000 (python -m scripts.check_et0), "
    "it ran 37% high in Colombia, 2% low in Ethiopia and 5% high in Central "
    "America, and the dry-month count differed in 17-24% of cells, by under 0.3 "
    "months on average. Where it runs high, water looks scarcer than it is: more dry "
    "months, more drought stress, a shorter growing period and lower wetness"
)


@dataclass(frozen=True)
class Et0Setting:
    """The run's ET0 method, as climate_variables.yaml states it."""

    method: str
    wind_height_m: float | None

    @classmethod
    def from_options(cls, options: object, path: Path | str) -> Et0Setting:
        """The setting from climate_variables.yaml's et0 block; path names the file in errors.

        Raises ValueError for anything but a mapping, an unknown method, a key the
        method does not take, or (Penman-Monteith) a wind height that is not a number
        of metres above FAO-56's 0.12 m reference grass.
        """
        if not isinstance(options, dict):
            raise ValueError(f"{path}: et0 must be a mapping with a method, got {options!r}")
        method = options.get("method")
        if method not in _METHODS:
            raise ValueError(f"{path}: et0.method must be one of {list(_METHODS)}, got {method!r}")
        unknown = sorted(set(options) - _OPTIONS[method])
        if unknown:
            raise ValueError(
                f"{path}: et0 does not take {', '.join(unknown)} with method {method} "
                f"(it takes {', '.join(sorted(_OPTIONS[method]))})"
            )
        if method == "hargreaves":
            return cls("hargreaves", None)
        height = options.get("wind_height_m")
        if isinstance(height, bool) or not isinstance(height, int | float):
            raise ValueError(
                f"{path}: et0.wind_height_m must state the height the wind was measured "
                f"at, in metres, got {height!r}"
            )
        if height <= _REFERENCE_GRASS_M:
            raise ValueError(
                f"{path}: et0.wind_height_m must be above FAO-56's 0.12 m reference grass, "
                f"got {height!r}"
            )
        return cls("penman_monteith", float(height))

    def caveat(self) -> str:
        """What the method cannot see, said with every result of a crop that reads ET0."""
        if self.method == "hargreaves":
            return _HARGREAVES_CAVEAT
        return (
            "solar radiation, wind and relative humidity are held at 1970-2000 normals for "
            "every period, with each period's own temperatures, so a change in sunshine, "
            "wind or humidity, past or projected, is not seen; WorldClim does not publish "
            f"its wind's measurement height, read as {self.wind_height_m:g} m "
            "(climate_variables.yaml)"
        )

    def worldclim(self, base_dir: Path, resolution: str = "10m") -> Et0Method:
        """The method on WorldClim 2.1's normals (Penman-Monteith's held inputs)."""
        if self.method == "hargreaves":
            return Hargreaves()
        return PenmanMonteith(WorldClimPenmanMonteithData(base_dir, self.wind_height_m, resolution))
