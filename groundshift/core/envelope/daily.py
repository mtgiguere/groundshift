"""Daily weather from monthly climate: the pseudo-daily seasonal curve.

GAEZ versions before v4 ran their daily calculations on "pseudo-daily data
generated from monthly observation data" (FAO & IIASA 2021, GAEZ v4 Model
Documentation, Ch. 3); v4 uses daily weather. Groundshift's sources are
monthly, so it does the same as those versions: monthly means become daily
values by linear interpolation between mid-month days, and each month's rain
and reference evapotranspiration are spread over its days the same way, as
daily rates. A rain day therefore never stands out: real rain falls in fewer,
larger showers, part of which runs off.

The snow balance (GAEZ v4 Ch. 3) is here too, as both the winter test and the
crop water balance keep snow on the ground.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from groundshift.core.envelope.et0 import reference_et0
from groundshift.core.envelope.monthly import MonthlyClimate

DAYS = 365
_DAYS_IN_MONTH = np.array((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), dtype="float64")
# 0-based day of the 15th of each month in a 365-day year: the days et0 reads its
# months on (FAO-56's J, counted from 1).
MID_MONTH = np.cumsum(np.concatenate([[0], _DAYS_IN_MONTH[:-1]])).astype(int) + 14

# GAEZ v4 Ch. 3 snow balance (also Fischer et al. 2002): precipitation is snow
# below a 0 °C maximum, which melts at 5.5 mm per °C of maximum above it.
_SNOW_BELOW_C = 0.0
_MELT_MM_PER_C = 5.5


def _interpolation_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each day of the year, the mid-months either side (as months 0-11) and the
    later one's weight. The nodes repeat a year either side, so the year wraps."""
    day = np.arange(DAYS)
    nodes = np.concatenate([MID_MONTH - DAYS, MID_MONTH, MID_MONTH + DAYS])
    months = np.tile(np.arange(12), 3)
    hi = np.searchsorted(nodes, day, side="right")
    lo = hi - 1
    w = (day - nodes[lo]) / (nodes[hi] - nodes[lo])
    return months[lo], months[hi], w


_LO, _HI, _W = _interpolation_weights()


def pseudo_daily(monthly: np.ndarray) -> np.ndarray:
    """365 daily values from 12 monthly means (last axis), linear between mid-months
    and wrapping across the new year."""
    return monthly[..., _LO] * (1 - _W) + monthly[..., _HI] * _W


@dataclass(frozen=True)
class DailyWeather:
    """Each cell's year, day by day: (cells, 365) arrays.

    ta and tx: mean and maximum temperature, °C; pr: precipitation, mm/day;
    et0: reference evapotranspiration, mm/day.
    """

    ta: np.ndarray
    tx: np.ndarray
    pr: np.ndarray
    et0: np.ndarray

    def __len__(self) -> int:
        return len(self.ta)

    def rows(self, index: np.ndarray) -> DailyWeather:
        """The same weather for a subset of cells."""
        return DailyWeather(self.ta[index], self.tx[index], self.pr[index], self.et0[index])


def daily_weather(climate: MonthlyClimate) -> tuple[DailyWeather, np.ndarray]:
    """The pseudo-daily year of every cell (y and x flattened, in that order),
    and which cells have a month missing. Missing cells hold zeros. ET0 is the
    climate's own, by the run's method (core/envelope/et0.py); raises ValueError if
    the climate carries none."""

    def months(da):
        return da.transpose(..., "month").values.reshape(-1, 12)

    ta, tx, pr = months(climate.tavg), months(climate.tmax), months(climate.prec)
    et0 = months(reference_et0(climate).transpose(*climate.tavg.dims))
    missing = np.isnan(ta).any(axis=1) | np.isnan(tx).any(axis=1) | np.isnan(pr).any(axis=1)
    missing |= np.isnan(et0).any(axis=1)

    def curve(values):
        return pseudo_daily(np.where(missing[:, None], 0.0, values))

    # Rain and ET0 are monthly totals, mm: as daily rates, mm/day, before the curve.
    weather = DailyWeather(
        ta=curve(ta),
        tx=curve(tx),
        pr=curve(pr / _DAYS_IN_MONTH),
        et0=curve(et0 / _DAYS_IN_MONTH),
    )
    return weather, missing


def snow_day(
    sb: np.ndarray, ta: np.ndarray, tx: np.ndarray, pr: np.ndarray, et0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One day of GAEZ's snow balance: the snow left, the rain, and the melt, mm.

    From the day before's snow water sb (mm), the day's mean and maximum
    temperature (°C), precipitation and ET0 (mm/day), for each row.

    Sb_j = Sb_j-1 - Sm - ks * ETm + Psnow (GAEZ v4 Ch. 3). Sublimation takes
    0.1 (mean below 0 °C) or 0.2 (above) of reference evapotranspiration once
    the maximum is above 0 °C; GAEZ gives 0.2 for means from 0 to 5 °C and is
    silent above, where 0.2 is used too.
    """
    warm = tx > _SNOW_BELOW_C
    if warm.all() and not sb.any():
        # No snow lies and none falls: all rain, no melt, nothing to sublimate.
        return sb, pr, np.zeros_like(pr, dtype="float64")
    snow = np.where(warm, 0.0, pr)
    rain = np.where(warm, pr, 0.0)
    melt = np.where(warm, np.minimum(_MELT_MM_PER_C * (tx - _SNOW_BELOW_C), sb), 0.0)
    ks = np.where(warm, np.where(ta < 0.0, 0.1, 0.2), 0.0)
    return np.maximum(sb - melt - ks * et0 + snow, 0.0), rain, melt
