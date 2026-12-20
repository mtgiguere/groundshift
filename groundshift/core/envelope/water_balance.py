"""Evaporative demand and dry months, from monthly temperature and rainfall.

Reference evapotranspiration (ET0) uses FAO-56's temperature-only Hargreaves
equation (Allen et al. 1998, Eq. 52). The full Penman-Monteith equation needs
radiation, humidity and wind, which projections do not carry; one method for
baselines and projections keeps them comparable. FAO-56 asks that Hargreaves be
checked against Penman-Monteith in each new region: it tends to underpredict in
high wind and overpredict in humid conditions. scripts/check_et0.py does that
check; its figures are in the Hargreaves caveat (calculators.py).

Extraterrestrial radiation is FAO-56 Eqs. 21-25, evaluated on the 15th of each
month as FAO-56's Annex 2 tables are (within 1% of the monthly average outside
frozen periods). FAO-56 notes the equations have limited validity in winter
beyond 55° latitude.

A month is dry when rainfall is below a fraction of ET0, by default half: the
threshold FAO's agro-ecological zoning uses for the growing period (FAO 1996,
Agro-ecological zoning guidelines, Soils Bulletin 73: rains become effective
"once P is equal to, or exceeds, half ET"). This counts dry months; it is not
the full length-of-growing-period procedure, which also adds soil moisture
reserves and requires runs of moist months.
"""

import numpy as np
import xarray as xr

from groundshift.core.envelope.monthly import MonthlyClimate

# Day of the year of the 15th of each month, in a 365-day year.
_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MID_MONTH_DAY = tuple(int(sum(_DAYS_IN_MONTH[:i])) + 15 for i in range(12))

_SOLAR_CONSTANT = 0.0820  # MJ m-2 min-1 (FAO-56)
_MJ_TO_MM = 0.408  # FAO-56 Eq. 20: equivalent evaporation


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
    """Daily reference evapotranspiration, mm (FAO-56 Eq. 52).

    Ra in mm/day of equivalent evaporation. Floored at zero: below a mean of
    -17.8 °C the equation turns negative, where there is no demand to speak of.
    """
    tmean = (tmin + tmax) / 2
    return np.maximum(0.0023 * (tmean + 17.8) * np.sqrt(tmax - tmin) * ra_mm, 0.0)


def monthly_et0(climate: MonthlyClimate) -> xr.DataArray:
    """Monthly ET0 totals, mm: the rate on the 15th times the days in the month.

    Each cell's latitude is its y coordinate.
    """
    latitude = climate.tmin["y"]
    month = climate.tmin["month"]
    day = xr.DataArray(list(MID_MONTH_DAY), dims="month", coords={"month": month})
    days = xr.DataArray(list(_DAYS_IN_MONTH), dims="month", coords={"month": month})
    ra_mm = _MJ_TO_MM * extraterrestrial_radiation(latitude, day)
    return hargreaves_et0(climate.tmin, climate.tmax, ra_mm) * days


def dry_months(
    climate: MonthlyClimate, fraction: float = 0.5, et0: xr.DataArray | None = None
) -> xr.DataArray:
    """Months whose rainfall is below `fraction` of ET0. A missing month makes the cell missing.

    ET0 is Hargreaves (monthly_et0) unless monthly totals are given, as the
    Penman-Monteith check (scripts/check_et0.py) gives them.
    """
    if et0 is None:
        et0 = monthly_et0(climate)
    known = climate.prec.notnull() & et0.notnull()
    dry = (climate.prec < fraction * et0).where(known)
    return dry.sum("month", skipna=False)
