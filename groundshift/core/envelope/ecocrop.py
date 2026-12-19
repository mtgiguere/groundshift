"""Ecocrop's planting-window method: is there a season long enough for the crop?

FAO Ecocrop's temperature and rainfall limits describe the crop's own growing
season, not the year. Hijmans's Recocrop (R package, cropmodels/Recocrop,
GPL; R/params.R and src/ecocrop.cpp, 2020) turns them into a score with
monthly climate, and this module follows that code step by step:

1. Season length: the shortest crop cycle plus up to 30 days (GMIN +
   min(30, GMAX - GMIN)), rounded to 15 days.
2. Monthly values are interpolated to 24 half-months: the 15th takes the
   month's value, the 1st the mean of that month and the one before.
3. Each half-month is scored on mean temperature, on rainfall (Ecocrop's
   season totals turned into monthly limits by dividing by the cycle length
   in months, wider at the ends: (mean cycle ± 30 days) / 30), and, when the
   profile gives one, on minimum temperature against the killing temperature
   (KTMP - 1 to KTMP + 1).
4. A planting date's score is its season's worst half-month; the cell's
   score is the best planting date, wrapping across the new year.

The result is one score per cell, 0 to 1, scored alongside the profile's
other thresholds (minimum of all).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.monthly import Calculator, MonthlyClimate

_ORDER = ("viable_min", "optimal_min", "optimal_max", "viable_max")
_HALF_MONTH_DAYS = 15


def half_months(monthly: np.ndarray) -> np.ndarray:
    """12 monthly values (first axis) to 24 half-months: 1st, 15th of each month."""
    before = np.roll(monthly, 1, axis=0)
    steps = np.empty((24, *monthly.shape[1:]), dtype="float64")
    steps[0::2] = (monthly + before) / 2
    steps[1::2] = monthly
    return steps


def best_planting_window(step_scores: np.ndarray, window: int) -> np.ndarray:
    """Best over 24 planting dates of the worst score in the next `window` half-months."""
    worst = np.stack([np.roll(step_scores, -k, axis=0) for k in range(window)]).min(axis=0)
    return worst.max(axis=0)


def _trapezoid(values: np.ndarray, limits: tuple[float, float, float, float]) -> np.ndarray:
    vmin, omin, omax, vmax = limits
    with np.errstate(invalid="ignore", divide="ignore"):
        rising = (values - vmin) / (omin - vmin)
        falling = (vmax - values) / (vmax - omax)
    score = np.where(values < omin, rising, np.where(values > omax, falling, 1.0))
    score = np.where((values < vmin) | (values > vmax), 0.0, score)
    return np.where(np.isnan(values), np.nan, score)


@dataclass(frozen=True)
class EcocropSeason:
    """One crop's Ecocrop limits, scored by planting window."""

    cycle_min_days: int
    cycle_max_days: int
    mean_temp_c: tuple[float, float, float, float]
    season_rain_mm: tuple[float, float, float, float] | None = None
    killing_temp_c: float | None = None

    @classmethod
    def from_profile(cls, block: dict) -> EcocropSeason:
        if block.get("method") != "ecocrop":
            raise ValueError("growing_season: method must be 'ecocrop'.")
        cycle = block["crop_cycle_days"]
        killing = block.get("killing_temp_c")
        return cls(
            cycle_min_days=int(cycle["min"]),
            cycle_max_days=int(cycle["max"]),
            mean_temp_c=tuple(float(block["mean_temp_c"][k]) for k in _ORDER),
            season_rain_mm=(
                tuple(float(block["season_rain_mm"][k]) for k in _ORDER)
                if block.get("season_rain_mm")
                else None
            ),
            killing_temp_c=None if killing is None else float(killing),
        )

    @property
    def duration_days(self) -> int:
        days = self.cycle_min_days + min(30, self.cycle_max_days - self.cycle_min_days)
        return _HALF_MONTH_DAYS * round(days / _HALF_MONTH_DAYS)

    @property
    def monthly_rain_mm(self) -> tuple[int, int, int, int] | None:
        if self.season_rain_mm is None:
            return None
        mean = (self.cycle_min_days + self.cycle_max_days) / 2
        wide, narrow = (
            (mean + 30, mean - 30) if self.cycle_max_days > self.cycle_min_days else (mean, mean)
        )
        divisors = (wide, (mean + wide) / 2, (mean + narrow) / 2, narrow)
        return tuple(
            round(r / (d / 30)) for r, d in zip(self.season_rain_mm, divisors, strict=True)
        )

    def score(self, climate: MonthlyClimate) -> xr.DataArray:
        tavg = climate.tavg.transpose("month", ...)
        steps = [_trapezoid(half_months(tavg.values), self.mean_temp_c)]
        if self.monthly_rain_mm is not None:
            prec = half_months(climate.prec.transpose("month", ...).values)
            steps.append(_trapezoid(prec, self.monthly_rain_mm))
        if self.killing_temp_c is not None:
            k = self.killing_temp_c
            tmin = half_months(climate.tmin.transpose("month", ...).values)
            steps.append(_trapezoid(tmin, (k - 1, k + 1, math.inf, math.inf)))
        step_scores = np.minimum.reduce(steps)
        window = math.ceil(self.duration_days / _HALF_MONTH_DAYS)
        best = best_planting_window(step_scores, window)
        template = tavg.isel(month=0, drop=True)
        return template.copy(data=best)

    def calculator(self) -> Calculator:
        definition = (
            f"FAO Ecocrop planting-window score (Recocrop, Hijmans): best {self.duration_days}-day "
            f"season, every half-month within mean temperature "
            f"{'/'.join(f'{t:g}' for t in self.mean_temp_c)} °C"
        )
        if self.monthly_rain_mm is not None:
            rain = "/".join(str(r) for r in self.monthly_rain_mm)
            definition += f" and monthly rainfall {rain} mm"
        caveat = ""
        if self.killing_temp_c is not None:
            definition += f", minimum temperature above {self.killing_temp_c:g} °C"
            caveat = (
                "killing cold is checked against the monthly mean minimum temperature, "
                "which is milder than the coldest nights, so frost kill may be missed"
            )
        return Calculator(self.score, definition, caveat)
