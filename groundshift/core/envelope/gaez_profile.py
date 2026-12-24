"""GAEZ v4 temperature-profile seasons: a crop type scored as GAEZ scores it.

FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en),
Appendix 4-3, with each crop type's numbers in GAEZv4_Appendices.xlsx (FAO's
GAEZ v4 data repository, data/documentation/): Table A4-3.3 for the
temperature-profile constraints of cereals, Table A4-6.1 for each type's crop
cycles and heat units. A profile states them; this module applies them:

1. Monthly means become the pseudo-daily seasonal curve (daily.pseudo_daily),
   the curve GAEZ reads temperature profiles from.
2. Each day falls in a 5 °C class of mean temperature (Table A4-3.1: L1 above
   30 °C, L2 25-30 ... L9 below -5), split by the temperature trend: "a" while
   the curve rises, "b" while it falls. A class holds its upper bound, so the
   days in L1-L6 are the days above 5 °C, GAEZ's LGPt5. On a flat curve the
   trend is taken as falling; GAEZ does not say.
3. For each crop cycle and each start day, each constraint counts the cycle's
   days in its classes against three thresholds, given as fractions of the
   cycle: 'optimum', 'sub-optimum' and 'not suitable'. GAEZ's Type B function
   scores it: 1 up to the optimum threshold, 0.75 at the sub-optimum, the same
   line beyond, 0 past the not-suitable threshold, none for "n.a." (Figure
   A4-3.1).
4. Heat units, the sum of mean daily temperatures above a base of 0 °C over
   the cycle (Ch. 4, "Accumulated temperature sum"), score 1 in the optimum
   range, 0.75 at the edge of the range, 0 outside it, as the winter test does.
5. The start day must fall on the profile's trend, if it names one ("T trend
   downward": a start while the curve falls; our reading of GAEZ's words).
   Some types need every day of the year above 5 °C (LGPT05 >= 365).
6. Every day of the cycle must be above 5 °C: crop cycles "are matched with
   LGPt5", and the hibernating crops (winter.py) "are the only annual crop/LUTs
   considered for cultivation at daily average temperatures <5C" (Ch. 4).
7. Some types need a number of days a year with a cool minimum (tropical wheat:
   NDN16, the "Number of days with minimum daily temperature < 16°C", Appendix
   4-3), counted on the seasonal curve of monthly minimums and scored by Type B
   in days, as a constraint of every calendar. Over the year, not the cycle (ours:
   GAEZ lists it with LGPT05, a count over the year, and its 120-day optimum
   would be out of reach of a 100-day cycle).

A calendar scores the lowest of its factors; the cell, its best calendar. When
the profile judges water by GAEZ's crop water balance (crop_water.py), each
calendar's score is multiplied by its water factor, as GAEZ multiplies yield by
fc2, before the best is chosen. The water factor is computed for every fifth
sowing day and interpolated between (ours, to keep the run time down: one
balance a day for every start and cycle would take five times as long). GAEZ
also keeps each type to some thermal climates (Table A4-6.1). A profile names
the ones its type is kept out of (not_in); telling them apart needs elevation,
so climate_envelope.py applies them with in_thermal_climate, which tells all of
THERMAL_CLIMATES apart (Table 3-1). A profile may leave out a climate the type's
own needs already rule out (a month below 5 °C fails "every day above 5 °C";
arctic months reach no heat-unit range).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.agro_climatic import AgroClimatic, measure
from groundshift.core.envelope.crop_water import CropWater
from groundshift.core.envelope.daily import daily_weather
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate
from groundshift.core.envelope.winter import WinterSeason, pseudo_daily

_DAYS = 365
# The water factor is computed for every fifth sowing day (365 = 73 x 5).
_WATER_STEP_DAYS = 5
_WATER_STARTS = np.arange(0, _DAYS, _WATER_STEP_DAYS)
# Table A4-3.1: class Lk holds mean temperatures in (lower, upper].
_CLASS_BOUNDS = {
    1: (30.0, np.inf),
    2: (25.0, 30.0),
    3: (20.0, 25.0),
    4: (15.0, 20.0),
    5: (10.0, 15.0),
    6: (5.0, 10.0),
    7: (0.0, 5.0),
    8: (-5.0, 0.0),
    9: (-np.inf, -5.0),
}
CLASSES = tuple(f"L{k}{t}" for k in _CLASS_BOUNDS for t in "ab")
# GAEZ v4 Table 3-1: from monthly means corrected to sea level at 0.55 °C per
# 100 m, the tropics have every month above 18 °C; their lowland has an actual
# annual mean above 20 °C, their highland not ("warm in tropical zones refers to
# annual mean temperatures above 20⁰C", Ch. 3, Thermal zones). 20 °C exactly is
# taken as highland (ours: the table says above and below). The subtropics
# have every month above 5 °C and 8-12 above 10 °C; the temperate zone 4 or
# more months above 10 °C, the boreal 1-3, the arctic none. The table asks the
# temperate and boreal zones for a month below 5 °C too, which leaves a cool,
# mild year (every month above 5 °C, 4-7 above 10 °C) in no climate; it is
# classed by its months above 10 °C, as PyAEZ does (FAO & GIC-AIT,
# pyaez/ClimateRegime.py, getThermalClimate). PyAEZ also asks the tropics for
# less than 15 °C between the warmest and coldest month, which GAEZ's table
# does not; it is not asked here.
_TROPICS_ABOVE_C = 18.0
_LAPSE_C_PER_M = 0.0055
_TROPICAL_LOWLAND_ABOVE_C = 20.0
_SUBTROPICS_ABOVE_C = 5.0
_GROWING_MONTH_C = 10.0
THERMAL_CLIMATES = (
    "tropical lowland", "tropical highland", "subtropics", "temperate", "boreal", "arctic",
)  # fmt: skip
# A day-to-day change smaller than this is flat (float rounding, not weather).
_FLAT_C = 1e-9
# Cells scored at once, to bound memory (two years of daily counts per class).
_CHUNK_CELLS = 1024

# The monthly means in_thermal_climate reads (MonthStats), as calculators the
# sources run (climate_envelope.py).
COLDEST_MONTH = Calculator(
    lambda climate: climate.tavg.min("month"), "coldest month's mean temperature", ""
)
ANNUAL_MEAN = Calculator(lambda climate: climate.tavg.mean("month"), "annual mean temperature", "")


def _kth_warmest(k: int) -> Calculator:
    """The mean temperature of the k-th warmest month (1: the warmest), °C."""

    def compute(climate: MonthlyClimate) -> xr.DataArray:
        return climate.tavg.reduce(
            lambda a, axis: np.sort(a, axis=axis).take(-k, axis=axis), dim="month"
        )

    return Calculator(compute, f"mean temperature of the month ranked {k} by warmth", "")


WARMEST_MONTH = _kth_warmest(1)
FOURTH_WARMEST = _kth_warmest(4)
EIGHTH_WARMEST = _kth_warmest(8)


@dataclass(frozen=True)
class MonthStats:
    """The monthly means Table 3-1 reads, per cell, °C: 'eight or more months above
    10 °C' is the eighth-warmest month above 10 °C."""

    coldest: np.ndarray
    eighth_warmest: np.ndarray
    fourth_warmest: np.ndarray
    warmest: np.ndarray
    annual_mean: np.ndarray


def class_days(ta: np.ndarray, warming: np.ndarray) -> dict[str, np.ndarray]:
    """For each class, whether each day (cells, days) falls in it: 'a' on warming
    days, 'b' on the others."""
    out = {}
    for k, (lo, hi) in _CLASS_BOUNDS.items():
        inside = (ta > lo) & (ta <= hi)
        out[f"L{k}a"] = inside & warming
        out[f"L{k}b"] = inside & ~warming
    return out


def type_b(
    value: np.ndarray, optimum: float, sub_optimum: float, not_suitable: float | None,
    at_most: bool,
) -> np.ndarray:  # fmt: skip
    """GAEZ's Type B constraint factor (Figure A4-3.1), 0-1.

    at_most: the thresholds are upper limits (else lower ones). 1 up to the optimum
    threshold, 0.75 at the sub-optimum, the same line beyond, 0 past not_suitable
    (None, "n.a.": no cut-off). Equal optimum and sub-optimum make a step: 1 up to
    the optimum, 0 beyond.
    """
    if not at_most:
        value, optimum, sub_optimum = -value, -optimum, -sub_optimum
        not_suitable = None if not_suitable is None else -not_suitable
    if optimum == sub_optimum:
        return (value <= optimum).astype("float64")
    # At or below the optimum the line is at 1 or above: clipped to 1.
    factor = np.clip(1.0 - 0.25 * (value - optimum) / (sub_optimum - optimum), 0.0, 1.0)
    if not_suitable is not None:
        factor[value > not_suitable] = 0.0
    return factor


def type_a(
    value: np.ndarray, optimum: float, sub_optimum: float, not_suitable: float, at_most: bool
) -> np.ndarray:
    """GAEZ's Type A constraint factor (Figure A4-3.1): 1 at the optimum threshold,
    0.75 at the sub-optimum, 0 at the not-suitable threshold, straight lines between
    (Ch. 4's sugarcane example). at_most: the thresholds are upper limits (else lower
    ones). Missing stays missing."""
    value = np.asarray(value, dtype="float64")
    if at_most:
        value, optimum, sub_optimum, not_suitable = -value, -optimum, -sub_optimum, -not_suitable
    factor = np.ones_like(value)
    with np.errstate(invalid="ignore"):
        if optimum > sub_optimum:
            upper = 0.75 + 0.25 * (value - sub_optimum) / (optimum - sub_optimum)
            factor = np.where(value < optimum, upper, factor)
        if sub_optimum > not_suitable:
            lower = 0.75 * (value - not_suitable) / (sub_optimum - not_suitable)
            factor = np.where(value < sub_optimum, lower, factor)
        factor = np.where(value < not_suitable, 0.0, factor)
    return np.where(np.isnan(value), np.nan, np.clip(factor, 0.0, 1.0))


def in_thermal_climate(name: str, months: MonthStats, altitude_m: np.ndarray) -> np.ndarray:
    """Whether each cell is in one of GAEZ's thermal climates (Table 3-1).

    altitude_m in m; a cell of unknown altitude or temperature is in none. Raises
    ValueError for a name not in THERMAL_CLIMATES.
    """
    if name not in THERMAL_CLIMATES:
        raise ValueError(
            f"Thermal climate '{name}' is unknown; known: {', '.join(THERMAL_CLIMATES)}."
        )
    lapse = _LAPSE_C_PER_M * altitude_m
    # Unknown altitude or temperature is in no climate (not arctic by elimination).
    known = np.isfinite(lapse) & np.all(
        [np.isfinite(v) for v in (months.coldest, months.eighth_warmest, months.fourth_warmest,
                                  months.warmest, months.annual_mean)], axis=0,
    )  # fmt: skip
    tropics = months.coldest + lapse > _TROPICS_ABOVE_C
    lowland = months.annual_mean > _TROPICAL_LOWLAND_ABOVE_C
    subtropics = (
        ~tropics
        & (months.coldest + lapse > _SUBTROPICS_ABOVE_C)
        & (months.eighth_warmest + lapse > _GROWING_MONTH_C)
    )
    temperate = ~tropics & ~subtropics & (months.fourth_warmest + lapse > _GROWING_MONTH_C)
    boreal = ~tropics & ~subtropics & ~temperate & (months.warmest + lapse > _GROWING_MONTH_C)
    return (
        known
        & {
            "tropical lowland": tropics & lowland,
            "tropical highland": tropics & ~lowland,
            "subtropics": subtropics,
            "temperate": temperate,
            "boreal": boreal,
            "arctic": ~tropics & ~subtropics & ~temperate & ~boreal,
        }[name]
    )


@dataclass(frozen=True)
class Constraint:
    """A temperature-profile constraint: the days in these classes, at most (else at
    least) the optimum, sub-optimum and not-suitable thresholds (None: "n.a.")."""

    classes: tuple[str, ...]
    at_most: bool
    thresholds: tuple[float, float, float | None]  # fractions of the cycle (perennial: year)


@dataclass(frozen=True)
class ProfileSeason:
    """One GAEZ crop type, scored on its best calendar (the module's note).

    cycles: each cycle's days and its heat-unit limits (°C days: lowest, optimum
    low, optimum high, highest); trend: the start day's "upward" or "downward"
    trend, or None; lgpt5_min_days: days a year above 5 °C the type needs;
    not_in: thermal climates it is kept out of; water and wetness: GAEZ's crop
    water balance and agro-climatic constraints, when the profile judges by them.
    """

    name: str
    cycles: tuple[tuple[int, tuple[float, float, float, float]], ...]
    constraints: tuple[Constraint, ...]
    trend: str | None
    lgpt5_min_days: int | None
    not_in: tuple[str, ...]
    water: CropWater | None = None
    wetness: AgroClimatic | None = None
    # Days a year with a minimum below below_c: (below_c, (optimum, sub-optimum,
    # not suitable)), at least.
    min_temp_days: tuple[float, tuple[float, float, float | None]] | None = None

    @classmethod
    def from_profile(
        cls, block: dict, water: CropWater | None = None, wetness: AgroClimatic | None = None
    ) -> ProfileSeason:
        """From one gaez_seasons entry; raises ValueError unless its method is
        'gaez_profile'."""
        if block.get("method") != "gaez_profile":
            raise ValueError(
                f"GAEZ profile season: method '{block.get('method')}' is unknown; "
                "the method is 'gaez_profile'."
            )
        constraints = []
        for c in block["constraints"]:
            at_most = "at_most" in c
            values = c["at_most"] if at_most else c["at_least"]
            optimum, sub_optimum, not_suitable = values
            constraints.append(
                Constraint(
                    classes=tuple(c["days_in"]),
                    at_most=at_most,
                    thresholds=(
                        float(optimum),
                        float(sub_optimum),
                        None if not_suitable is None else float(not_suitable),
                    ),
                )
            )
        return cls(
            name=str(block["name"]),
            cycles=tuple(
                (int(c["days"]), tuple(float(v) for v in c["heat_units"])) for c in block["cycles"]
            ),
            constraints=tuple(constraints),
            trend=block.get("trend"),
            lgpt5_min_days=block.get("lgpt5_min_days"),
            not_in=tuple(block.get("not_in") or ()),
            water=water,
            wetness=wetness,
            min_temp_days=_min_temp_days(block.get("min_temp_days")),
        )

    @property
    def cycle_names(self) -> tuple[str, ...]:
        """The cycles as GAEZ's tables name them, in days."""
        return tuple(str(days) for days, _ in self.cycles)

    def score(self, climate: MonthlyClimate) -> xr.DataArray:
        """Each cell's best calendar, 0-1; NaN where a month is missing (with water or
        wetness, a month of rainfall or ET0 too)."""
        tavg = climate.tavg.transpose(..., "month")
        dims = [d for d in tavg.dims if d != "month"]
        monthly = tavg.values.reshape(-1, 12)
        missing = np.isnan(monthly).any(axis=1)
        ta = pseudo_daily(np.where(missing[:, None], 0.0, monthly))
        # Cells short of the days above 5 °C the type needs score 0 whatever the
        # calendar; only the others are searched.
        eligible = ~missing
        if self.lgpt5_min_days is not None:
            eligible &= (ta > 5.0).sum(axis=1) >= self.lgpt5_min_days
        cool = np.ones(len(ta))
        if self.min_temp_days is not None:
            # A missing minimum is a missing mean: those cells are already out.
            tmin = climate.tmin.transpose(..., "month").values.reshape(-1, 12)
            cool = self._cool_factor(np.where(missing[:, None], 0.0, tmin))
            eligible &= cool > 0
        cells = np.flatnonzero(eligible)
        result = np.zeros(len(ta))
        weather = reference = wet = None
        if self.water is not None or self.wetness is not None:
            everyday, no_rain = daily_weather(climate)
            # A cell without rainfall cannot be judged on water.
            missing |= no_rain
            eligible &= ~no_rain
            cells = np.flatnonzero(eligible)
            weather = everyday.rows(cells)
            del everyday  # the rows are copied; free the rest before the balance runs
            reference = (self.water or self.wetness).soil.reference(weather)
            if self.wetness is not None:
                wet = measure(weather, reference)
        for lo in range(0, len(cells), _CHUNK_CELLS):
            part = np.arange(lo, min(lo + _CHUNK_CELLS, len(cells)))
            context = None
            if weather is not None:
                context = (
                    weather.rows(part),
                    reference.rows(part),
                    None if wet is None else wet.rows(part),
                )
            result[cells[part]] = self._score_curves(ta[cells[part]], context, cool[cells[part]])
        result = np.where(missing, np.nan, result).reshape(tavg.shape[:-1])
        # Only the coordinates the climate has: tavg[d] would invent 0..n-1 for the rest.
        return xr.DataArray(
            result, dims=dims, coords={d: tavg[d] for d in dims if d in tavg.coords}
        )

    def _cool_factor(self, tmin: np.ndarray) -> np.ndarray:
        """Type B on the days a year with a minimum below the type's limit."""
        below_c, (optimum, sub_optimum, not_suitable) = self.min_temp_days
        days = (pseudo_daily(tmin) < below_c).sum(axis=1).astype("float64")
        return type_b(days, optimum, sub_optimum, not_suitable, at_most=False)

    def _score_curves(self, ta: np.ndarray, context=None, cool=None) -> np.ndarray:
        """The best calendar's score for each seasonal curve (cells, 365).

        context: the cells' daily weather, reference balance and wetness (None
        without water or wetness); cool: each cell's cool-night factor.
        """
        n = len(ta)
        # Rising or falling: the slope of the curve through each day (cyclic);
        # rounding noise on a flat stretch is not a rise.
        slope = np.roll(ta, -1, axis=1) - np.roll(ta, 1, axis=1)
        warming = slope > _FLAT_C
        days = class_days(ta, warming)

        # Running totals over two years, so a cycle can run past the year's end:
        # a cycle of d days from day i holds total[i + d] - total[i].
        def running(a, dtype):
            out = np.zeros((n, 2 * _DAYS + 1), dtype=dtype)
            np.cumsum(np.concatenate([a, a], axis=1), axis=1, dtype=dtype, out=out[:, 1:])
            return out

        sums = [
            running(sum(days[k].astype("int16") for k in c.classes), "int32")
            for c in self.constraints
        ]
        # Every day of a calendar that scores is above 5 °C (below), so the sum
        # of mean temperatures is the sum above GAEZ's 0 °C base.
        heat = running(ta, "float64")
        cold = running((ta <= 5.0).astype("int16"), "int32")
        # Point 5 above: the start days the profile's trend allows.
        allowed = np.ones((n, _DAYS), dtype=bool)
        if self.trend == "upward":
            allowed = warming
        elif self.trend == "downward":
            allowed = ~warming
        best = np.zeros(n)
        for cycle, heat_units in self.cycles:
            within = lambda c: c[:, cycle : cycle + _DAYS] - c[:, :_DAYS]  # noqa: E731
            factor = WinterSeason.heat_factor(within(heat), heat_units)
            # Point 6 above: no day of the cycle at or below 5 °C.
            factor[within(cold) > 0] = 0.0
            if cool is not None:
                factor = np.minimum(factor, cool[:, None])
            for constraint, counted in zip(self.constraints, sums, strict=True):
                o, s, x = constraint.thresholds
                factor = np.minimum(
                    factor,
                    type_b(
                        within(counted),
                        o * cycle,
                        s * cycle,
                        None if x is None else x * cycle,
                        constraint.at_most,
                    ),
                )
            if context is not None and self.water is not None:
                factor = self._with_water(factor, allowed, context[:2], cycle)
            if context is not None and self.wetness is not None:
                factor = factor * self.wetness.factor(context[2], str(cycle))[:, None]
            best = np.maximum(best, np.where(allowed, factor, 0.0).max(axis=1))
        return best

    def _with_water(self, factor, allowed, water, cycle) -> np.ndarray:
        """Each calendar's score times its water factor."""
        live = np.flatnonzero((allowed & (factor > 0)).any(axis=1))
        if not live.size:
            return factor
        weather, reference = water
        # A grid start is needed where a sowing day it is interpolated into scores
        # above 0 on temperature (every_day); water cannot raise a 0.
        scored = (allowed & (factor > 0))[live]
        step = np.arange(_DAYS) // _WATER_STEP_DAYS
        needed = np.zeros((len(live), len(_WATER_STARTS)), bool)
        for k in (step, (step + 1) % len(_WATER_STARTS)):
            np.logical_or.at(needed, (slice(None), k), scored)
        grid = self.water.season_factor(weather, reference, live, _WATER_STARTS, cycle, needed)
        factor = factor.copy()
        factor[live] *= every_day(grid)
        return factor

    def calculator(self) -> Calculator:
        """The season as a Calculator: its score, definition and caveat."""
        cycles = ", ".join(str(days) for days, _ in self.cycles)
        rules = []
        if self.lgpt5_min_days is not None:
            rules.append(f"at least {self.lgpt5_min_days} days a year above 5 °C")
        if self.trend:
            rules.append(f"sown as temperatures go {'up' if self.trend == 'upward' else 'down'}")
        if self.min_temp_days is not None:
            below_c, (optimum, _, _) = self.min_temp_days
            rules.append(f"at least {optimum:g} days a year with a minimum below {below_c:g} °C")
        rules += [f"not in the {climate}" for climate in self.not_in]
        definition = (
            f"GAEZ v4 {self.name} (FAO & IIASA 2021, Tables A4-3.3 and A4-6.1): the best "
            f"calendar of {cycles} days, scored on heat units above 0 °C and on its days in "
            f"each 5 °C class of the year's rising and falling temperatures"
            + (f"; {', '.join(rules)}" if rules else "")
        )
        caveat = (
            "daily values are interpolated from monthly means, as GAEZ reads its temperature "
            "profile from the seasonal curve, so cold snaps and heat waves are not seen; "
        )
        if self.water is None:
            caveat += "rainfall and soil moisture during the season are not checked here"
        else:
            definition += f"; water: GAEZ v4 crop water balance, {self.water.name}"
            caveat += (
                "the water factor is computed for every fifth sowing day and interpolated between"
            )
        if self.wetness is not None:
            definition += (
                f"; wetness and frost: GAEZ v4 agro-climatic constraints, {self.wetness.crop}"
            )
        return Calculator(self.score, definition, caveat)


def _min_temp_days(block: dict | None):
    """A profile's min_temp_days block as (below_c, (optimum, sub-optimum, not
    suitable)), or None."""
    if block is None:
        return None
    optimum, sub_optimum, not_suitable = block["at_least"]
    return (
        float(block["below_c"]),
        (float(optimum), float(sub_optimum), None if not_suitable is None else float(not_suitable)),
    )


def every_day(grid: np.ndarray) -> np.ndarray:
    """A value for every sowing day from one for every fifth (rows, 73): linear
    between, wrapping across the new year."""
    day = np.arange(_DAYS)
    k = day // _WATER_STEP_DAYS
    w = (day % _WATER_STEP_DAYS) / _WATER_STEP_DAYS
    return grid[:, k] * (1 - w) + grid[:, (k + 1) % grid.shape[1]] * w
