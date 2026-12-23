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

When the profile judges water by GAEZ's crop water balance (crop_water.py),
each planting date is also scored on water over its season, from the 1st or
the 15th, and takes the smaller of the two, as Recocrop takes the worst of its
factors; the best planting date is then chosen on both. With GAEZ's
agro-climatic constraints (agro_climatic.py), each cell's planting dates are
also multiplied by its fc3 for the season's cycle.

The result is one score per cell, 0 to 1, scored alongside the profile's
other thresholds (minimum of all).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.agro_climatic import AgroClimatic, measure
from groundshift.core.envelope.crop_water import CropWater
from groundshift.core.envelope.daily import daily_weather
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate

_ORDER = ("viable_min", "optimal_min", "optimal_max", "viable_max")
_HALF_MONTH_DAYS = 15
_MONTH_STARTS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
# The day of the year (0-364) each half-month planting date falls on: the 1st, the 15th.
HALF_MONTH_STARTS = np.stack([_MONTH_STARTS, _MONTH_STARTS + 14], axis=1).ravel()


def half_months(monthly: np.ndarray) -> np.ndarray:
    """12 monthly values (first axis) to 24 half-months: 1st, 15th of each month."""
    before = np.roll(monthly, 1, axis=0)
    steps = np.empty((24, *monthly.shape[1:]), dtype="float64")
    steps[0::2] = (monthly + before) / 2
    steps[1::2] = monthly
    return steps


def planting_windows(step_scores: np.ndarray, window: int) -> np.ndarray:
    """For each of 24 planting dates, the worst score in the next `window` half-months,
    wrapping across the new year."""
    return np.stack([np.roll(step_scores, -k, axis=0) for k in range(window)]).min(axis=0)


def best_planting_window(step_scores: np.ndarray, window: int) -> np.ndarray:
    """Best over 24 planting dates of the worst score in the next `window` half-months."""
    return planting_windows(step_scores, window).max(axis=0)


def _trapezoid(values: np.ndarray, limits: tuple[float, float, float, float]) -> np.ndarray:
    """Ecocrop's score: 0 outside the viable limits, 1 within the optimum, linear
    between; NaN stays NaN. Limits: viable min, optimal min, optimal max, viable max."""
    vmin, omin, omax, vmax = limits
    with np.errstate(invalid="ignore", divide="ignore"):
        rising = (values - vmin) / (omin - vmin)
        falling = (vmax - values) / (vmax - omax)
    score = np.where(values < omin, rising, np.where(values > omax, falling, 1.0))
    score = np.where((values < vmin) | (values > vmax), 0.0, score)
    return np.where(np.isnan(values), np.nan, score)


@dataclass(frozen=True)
class EcocropSeason:
    """One crop's Ecocrop limits, scored by planting window.

    cycle_min_days and cycle_max_days: Ecocrop's GMIN and GMAX; mean_temp_c and
    season_rain_mm (season totals, mm): viable min, optimal min, optimal max, viable
    max; killing_temp_c: KTMP. water and wetness: GAEZ's crop water balance and
    agro-climatic constraints, when the profile judges water by them.
    """

    cycle_min_days: int
    cycle_max_days: int
    mean_temp_c: tuple[float, float, float, float]
    season_rain_mm: tuple[float, float, float, float] | None = None
    killing_temp_c: float | None = None
    water: CropWater | None = None
    wetness: AgroClimatic | None = None

    @classmethod
    def from_profile(
        cls, block: dict, water: CropWater | None = None, wetness: AgroClimatic | None = None
    ) -> EcocropSeason:
        """From the profile's growing_season block; raises ValueError unless its method
        is 'ecocrop'."""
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
            water=water,
            wetness=wetness,
        )

    @property
    def cycle_names(self) -> tuple[str, ...]:
        """The cycle as GAEZ's tables name it, in days."""
        return (str(self.duration_days),)

    @property
    def duration_days(self) -> int:
        """The season scored: GMIN + min(30, GMAX - GMIN) days, rounded to 15."""
        days = self.cycle_min_days + min(30, self.cycle_max_days - self.cycle_min_days)
        return _HALF_MONTH_DAYS * round(days / _HALF_MONTH_DAYS)

    @property
    def monthly_rain_mm(self) -> tuple[float, float, float, float] | None:
        """The season's rainfall limits as monthly limits, mm, rounded; None without them.

        Each is divided by a cycle in months, wider at the ends as Recocrop does: the
        viable minimum by (mean cycle + 30 days) / 30, the viable maximum by (mean
        cycle - 30 days) / 30, the optimum's halfway between those and the mean.
        """
        if self.season_rain_mm is None:
            return None
        mean = (self.cycle_min_days + self.cycle_max_days) / 2
        wide, narrow = (
            (mean + 30, mean - 30) if self.cycle_max_days > self.cycle_min_days else (mean, mean)
        )
        divisors = (wide, (mean + wide) / 2, (mean + narrow) / 2, narrow)
        # An open bound (no limit on that side) stays open.
        return tuple(
            round(r / (d / 30)) if math.isfinite(r) else r
            for r, d in zip(self.season_rain_mm, divisors, strict=True)
        )

    def score(self, climate: MonthlyClimate) -> xr.DataArray:
        """Each cell's best planting date, 0-1; a missing month makes the cell missing."""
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
        by_date = planting_windows(step_scores, window)
        if self.water is not None or self.wetness is not None:
            by_date = self._with_water(climate, by_date)
        template = tavg.isel(month=0, drop=True)
        return template.copy(data=by_date.max(axis=0))

    def _with_water(self, climate: MonthlyClimate, by_date: np.ndarray) -> np.ndarray:
        """Each planting date's score, the smaller of temperature and water, times
        the agro-climatic constraint factor fc3 for the season's cycle."""
        weather, missing = daily_weather(climate)
        flat = by_date.reshape(len(by_date), -1).copy()
        # A cell without rainfall cannot be judged on water.
        flat[:, missing] = np.nan
        # Cells no planting date suits on temperature stay 0 and skip the work.
        cells = np.flatnonzero(~missing & (np.nan_to_num(flat).max(axis=0) > 0))
        if cells.size:
            local = weather.rows(cells)
            reference = (self.water or self.wetness).soil.reference(local)
            if self.water is not None:
                # Water cannot raise a date that temperature scores 0, so it is not run.
                fc2 = self.water.season_factor(
                    local,
                    reference,
                    np.arange(len(cells)),
                    HALF_MONTH_STARTS,
                    self.duration_days,
                    needed=(np.nan_to_num(flat[:, cells]) > 0).T,
                )
                flat[:, cells] = np.minimum(flat[:, cells], fc2.T)
            if self.wetness is not None:
                fc3 = self.wetness.factor(measure(local, reference), str(self.duration_days))
                flat[:, cells] = flat[:, cells] * fc3[None, :]
        return flat.reshape(by_date.shape)

    def calculator(self) -> Calculator:
        """The season as a Calculator: its score, definition and caveat."""
        definition = (
            f"FAO Ecocrop planting-window score (Recocrop, Hijmans): best {self.duration_days}-day "
            f"season, every half-month within mean temperature "
            f"{'/'.join(f'{t:g}' for t in self.mean_temp_c)} °C"
        )
        if self.monthly_rain_mm is not None:
            limits = self.monthly_rain_mm
            if math.isinf(limits[0]) and math.isinf(limits[1]):
                definition += f" and monthly rainfall at most {limits[2]:g}/{limits[3]:g} mm"
            else:
                rain = "/".join(f"{r:g}" for r in limits)
                definition += f" and monthly rainfall {rain} mm"
        caveat = ""
        if self.killing_temp_c is not None:
            definition += f", minimum temperature above {self.killing_temp_c:g} °C"
            caveat = (
                "killing cold is checked against the monthly mean minimum temperature, "
                "which is milder than the coldest nights, so frost kill may be missed"
            )
        if self.water is not None:
            definition += f"; water: GAEZ v4 crop water balance, {self.water.name}"
        if self.wetness is not None:
            definition += (
                f"; wetness and frost: GAEZ v4 agro-climatic constraints, {self.wetness.crop}"
            )
        return Calculator(self.score, definition, caveat)
