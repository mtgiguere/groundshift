"""GAEZ v4 perennials: a tree crop scored over the year, as GAEZ scores it.

FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en), with
each crop's numbers in GAEZv4_Appendices.xlsx (FAO's GAEZ v4 data repository,
data/documentation/). An annual crop is sown and its best calendar searched for
(gaez_profile.py); a perennial stands in the field all year, so there is one
calendar, the year:

1. Temperature profile (Appendix 4-3; cocoa: Table A4-3.10): "Temperature
   profile requirements of perennial crops refer to year-round 5⁰C temperature
   intervals", N1-N9, whose days sum to 365. Days fall in the classes of
   annuals (Table A4-3.1, a class holding its upper bound; N1-N9 are L1-L9) on
   the pseudo-daily seasonal curve; a constraint counts the year's days in its
   classes against thresholds given as fractions of 365 days, scored by Type B
   (Figure A4-3.1: Type B "for all other requirements that limit the number of
   crop growth cycle days in different temperature profile classes").
2. Heat units: the sum of mean daily temperatures above 0 °C over the year
   (Ch. 4, "Accumulated temperature sum"; Table A4-6.1's ranges), scored as for
   annuals. Over the year, not the crop's cycle, is ours: GAEZ gives cocoa a
   300-day cycle and heat units of 7750-10950, which over 365 days is a mean of
   21.2-30.0 °C (optimum 23.3-26.7 °C) and over 300 days would be 25.8-36.5 °C.
3. Relative humidity (Ch. 4, "Diurnal temperature range and relative humidity
   conditions"; Appendix 4-3): RHavg and RHmin (core/envelope/humidity.py),
   scored by Type A, which GAEZ uses "for accumulated temperature sums and for
   constraint related to minimum and average relative humidity levels".
4. fc1 is the lowest of them all (Ch. 4: "the most severe of the individual
   temperature (and relative humidity) related reduction factors").
5. Water, rain-fed: GAEZ adjusts a perennial's harvest index for a short
   growing period (Ch. 4, "Adjustment of LAI and HI for perennial crops"; Table
   4-1): fpHI = (CYCeff - alpha) / beta, CYCeff = min(LGP, CYCmax), LGP the
   days of GAEZ's reference growing period (agro_climatic.growing_period_days).
   The adjustment applies when CYCeff "falls below a crop-specific critical
   threshold", alpha + beta: at most 1. Yield falls with the harvest index, so
   the score is multiplied by it. GAEZ's matching leaf-area adjustment (fpLAI)
   acts through its biomass model, which is not run here; for cocoa it reaches
   1 at the same 270 days. GAEZ publishes no crop water need (Kc, Ky) for its
   perennials, so no crop water balance is run.
6. Irrigated: CYCeff = min(LGPt10 or LGPt5, CYCmax). Not applied here,
   because it would be 1 wherever a crop scores: cocoa's profile allows no day at
   or below 15 °C, and arabica's at most a sixth of the year below 10 °C, which
   leaves more days than its alpha + beta (240).
7. Wetness and frost: GAEZ's agro-climatic constraints (agro_climatic.py), for
   the crop's cycle; the score is multiplied by fc3.

Thermal climates (Table A4-6.1) are applied by climate_envelope.py, as for
annuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.agro_climatic import AgroClimatic, growing_period_days, measure
from groundshift.core.envelope.crop_water import SoilWater
from groundshift.core.envelope.daily import daily_weather, pseudo_daily
from groundshift.core.envelope.gaez_profile import Constraint, class_days, type_a, type_b
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate
from groundshift.core.envelope.winter import WinterSeason
from groundshift.core.grid import require_same_grid

_DAYS = 365
# A day-to-day change smaller than this is flat (float rounding), as in gaez_profile.py.
_FLAT_C = 1e-9


@dataclass(frozen=True)
class HumidityLimit:
    """A relative-humidity limit: a held variable (humidity.RH_ANNUAL or
    RH_LOWEST_MONTH, 0-1), at most (else at least) its thresholds, scored by Type A."""

    variable: str
    at_most: bool
    thresholds: tuple[float, float, float]  # optimum, sub-optimum, not suitable


@dataclass(frozen=True)
class GrowingPeriodWater:
    """GAEZ v4's adjustment of a perennial's harvest index for its growing period
    (Ch. 4, Table 4-1): alpha and beta, in days, and the soil of the reference
    balance the growing period is counted on."""

    alpha: float
    beta: float
    soil: SoilWater

    def factor(self, lgp: np.ndarray, cycle_days: int) -> np.ndarray:
        """fpHI per cell, 0-1, from the growing period (days) and the cycle (CYCmax)."""
        effective = np.minimum(np.asarray(lgp, dtype="float64"), float(cycle_days))
        return np.clip((effective - self.alpha) / self.beta, 0.0, 1.0)

    def describe(self) -> str:
        """The method, printed with every result."""
        return (
            "GAEZ v4 reference water balance (FAO & IIASA 2021, Ch. 3): daily rain, snowmelt "
            f"and soil water ({self.soil.capacity_mm:g} mm held; depletion fraction "
            f"{self.soil.depletion:g}) against the reference crop's need, Kc x ET0; its "
            "growing period, days above 5 °C with ETa at least 0.4 of ETm, "
            "sets a perennial's harvest index (Ch. 4, Table 4-1); rain-fed relative yield, "
            "1 = no loss to a short growing period"
        )

    def caveat(self) -> str:
        """What the method cannot see, said with every result."""
        return (
            "rain is the month's total spread evenly over its days, which lengthens the "
            "growing period where rain falls in storms; the soil holds a reference "
            f"{self.soil.capacity_mm:g} mm, as GAEZ's reference balance does, whatever the real "
            "soil holds; GAEZ's "
            "matching leaf-area adjustment (Table 4-1) acts through its biomass model and is "
            "not applied"
        )


@dataclass(frozen=True)
class PerennialSeason:
    """One GAEZ perennial crop type, scored over the year (the module's note).

    cycle_days: GAEZ's cycle (CYCmax), which names its rows in the loss tables;
    heat_units: lowest, optimum low, optimum high and highest sum over the year, °C
    days; not_in: thermal climates it is kept out of.
    """

    name: str
    cycle_days: int
    heat_units: tuple[float, float, float, float]
    constraints: tuple[Constraint, ...]  # thresholds as fractions of the year
    humidity: tuple[HumidityLimit, ...]
    not_in: tuple[str, ...]
    water: GrowingPeriodWater | None = None
    wetness: AgroClimatic | None = None

    @classmethod
    def from_profile(
        cls, block: dict, soil: SoilWater | None = None, wetness: AgroClimatic | None = None
    ) -> PerennialSeason:
        """From one gaez_seasons entry; soil is the profile's water_balance soil, which
        an entry with water needs. Raises ValueError for another method or a missing
        soil."""
        if block.get("method") != "gaez_perennial":
            raise ValueError(
                f"GAEZ perennial: method '{block.get('method')}' is unknown; "
                "the method is 'gaez_perennial'."
            )
        water = None
        if block.get("water"):
            if soil is None:
                raise ValueError(
                    f"GAEZ perennial '{block.get('name')}' counts its growing period on GAEZ's "
                    "reference water balance: the profile needs a water_balance for its soil."
                )
            alpha, beta = (float(v) for v in block["water"]["harvest_index"])
            water = GrowingPeriodWater(alpha, beta, soil)
        return cls(
            name=str(block["name"]),
            cycle_days=int(block["cycle_days"]),
            heat_units=tuple(float(v) for v in block["heat_units"]),
            constraints=tuple(_limit(c, Constraint, classes=tuple(c["days_in"]))
                              for c in block.get("constraints") or []),
            humidity=tuple(_limit(h, HumidityLimit, variable=str(h["variable"]))
                           for h in block.get("humidity") or []),
            not_in=tuple(block.get("not_in") or ()),
            water=water,
            wetness=wetness,
        )  # fmt: skip

    @property
    def cycle_names(self) -> tuple[str, ...]:
        """The cycle as GAEZ's tables name it, in days."""
        return (str(self.cycle_days),)

    @property
    def held_variables(self) -> tuple[str, ...]:
        """The humidity variables its limits read, each once."""
        return tuple(dict.fromkeys(h.variable for h in self.humidity))

    def score(self, climate: MonthlyClimate, held: dict[str, xr.DataArray]) -> xr.DataArray:
        """Each cell's score, 0-1, with the held humidity layers by variable name.

        NaN where a month or a humidity value is missing (with water or wetness, a
        month of rainfall or ET0 too). Raises ValueError if a layer the limits read
        is not given or is on another grid.
        """
        tavg = climate.tavg.transpose(..., "month")
        dims = [d for d in tavg.dims if d != "month"]
        monthly = tavg.values.reshape(-1, 12)
        missing = np.isnan(monthly).any(axis=1)
        ta = pseudo_daily(np.where(missing[:, None], 0.0, monthly))
        factor = self._temperature(ta)
        for limit in self.humidity:
            value = self._held(limit.variable, held, tavg).reshape(-1)
            missing |= np.isnan(value)
            o, s, x = limit.thresholds
            factor = np.minimum(factor, type_a(value, o, s, x, limit.at_most))
        if self.water is not None or self.wetness is not None:
            everyday, no_rain = daily_weather(climate)
            # A cell without rainfall cannot be judged on water.
            missing |= no_rain
            # Water and wetness only lower a score: cells at 0 need no balance.
            cells = np.flatnonzero(~missing & (factor > 0))
            weather = everyday.rows(cells)
            del everyday  # the rows are copied; free the rest before the balance runs
            soil = (self.water or self.wetness).soil
            reference = soil.reference(weather)
            if self.water is not None:
                lgp = growing_period_days(weather.ta, reference.eta, reference.etm)
                factor[cells] *= self.water.factor(lgp, self.cycle_days)
            if self.wetness is not None:
                factor[cells] *= self.wetness.factor(
                    measure(weather, reference), self.cycle_names[0]
                )
        result = np.where(missing, np.nan, factor).reshape(tavg.shape[:-1])
        # Only the coordinates the climate has: tavg[d] would invent 0..n-1 for the rest.
        return xr.DataArray(
            result, dims=dims, coords={d: tavg[d] for d in dims if d in tavg.coords}
        )

    def _temperature(self, ta: np.ndarray) -> np.ndarray:
        """The lowest of the heat-unit and temperature-profile factors, per cell, from
        each cell's seasonal curve (cells, 365)."""
        slope = np.roll(ta, -1, axis=1) - np.roll(ta, 1, axis=1)
        days = class_days(ta, slope > _FLAT_C)
        factor = WinterSeason.heat_factor(np.clip(ta, 0.0, None).sum(axis=1), self.heat_units)
        for c in self.constraints:
            counted = sum(days[k].sum(axis=1) for k in c.classes).astype("float64")
            o, s, x = c.thresholds
            # Thresholds are fractions of the year: as days.
            year = lambda v: None if v is None else v * _DAYS  # noqa: E731
            factor = np.minimum(factor, type_b(counted, year(o), year(s), year(x), c.at_most))
        return factor

    def _held(self, variable: str, held: dict[str, xr.DataArray], tavg) -> np.ndarray:
        """The held layer's values on the climate's grid (its dims, in its order)."""
        if variable not in held:
            raise ValueError(
                f"GAEZ perennial '{self.name}' is limited by {variable}, which the climate "
                "source did not give (core/envelope/humidity.py)."
            )
        grid = tavg.isel(month=0, drop=True)
        layer = held[variable]
        require_same_grid(grid, layer, what=f"The climate and its {variable}")
        return layer.transpose(*grid.dims).values

    def calculator(self, held: dict[str, xr.DataArray] | None = None) -> Calculator:
        """The season as a Calculator, with the held humidity layers it reads bound in."""
        held = dict(held or {})
        rules = [f"not in the {climate}" for climate in self.not_in]
        definition = (
            f"GAEZ v4 {self.name} (FAO & IIASA 2021, Tables A4-3.10 and A4-6.1): a perennial "
            f"scored over the year, on heat units above 0 °C ({self.heat_units[1]:g}-"
            f"{self.heat_units[2]:g} best) and on its days in each 5 °C class of the year"
        )
        if self.humidity:
            definition += (
                ", and on relative humidity: the annual mean and the lowest monthly mean, by "
                "GAEZ's Type A function"
            )
        if rules:
            definition += f"; {', '.join(rules)}"
        caveat = (
            "daily temperatures are interpolated from monthly means, as GAEZ reads its "
            "temperature profiles, so cold snaps and heat waves are not seen"
        )
        if self.humidity:
            caveat += (
                "; relative humidity is the same for every period (its source is named with "
                "the climate data), so a change in humidity, past or projected, is not seen"
            )
        if self.water is not None:
            definition += (
                f"; water: GAEZ v4's harvest index for the growing period (Ch. 4, Table 4-1), "
                f"(min(LGP, {self.cycle_days}) - {self.water.alpha:g}) / {self.water.beta:g}, "
                "at most 1"
            )
        else:
            caveat += "; rainfall and soil moisture are not checked here"
        if self.wetness is not None:
            definition += (
                f"; wetness and frost: GAEZ v4 agro-climatic constraints, {self.wetness.crop}"
            )
        return Calculator(lambda climate: self.score(climate, held), definition, caveat)


def _limit(block: dict, kind, **fields):
    """A Constraint or HumidityLimit from a block's at_most or at_least thresholds."""
    at_most = "at_most" in block
    optimum, sub_optimum, not_suitable = block["at_most" if at_most else "at_least"]
    thresholds = (
        float(optimum),
        float(sub_optimum),
        None if not_suitable is None else float(not_suitable),
    )
    return kind(at_most=at_most, thresholds=thresholds, **fields)
