"""GAEZ's test for hibernating (winter) crops, on monthly climate.

Winter wheat is sown in autumn, rests through a winter below 5 °C, needs that
cold to flower (vernalization), and finishes in spring and early summer.
FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en), tests
it like this, and this module follows it:

1. Dormancy is the days with mean temperature below 5 °C. GAEZ counts them, as
   it counts its temperature growing periods ("the number of days in the year
   when average daily temperature (Ta) is above" 5 °C, Ch. 3), so a mild spell
   does not end the winter. There must be some, and at most 200 (Ch. 4;
   Appendix 4-3). The dormant span, from the first of them to the last, is
   ours: GAEZ does not say how a broken winter is placed.
2. On dormancy days the mean temperature must stay above a minimum "between
   -8°C and -11°C depending on severity of continentality" (Table A4-3.2
   note), "snow-adjusted". Continentality is the difference between the
   warmest and coldest month: oceanic below 20 °C, continental above 35
   (Fischer et al. 2002, IIASA RR-02-002, Table 3.2). Between the two the
   limit is interpolated linearly; GAEZ does not say how, so that line is
   ours. Snow lowers it by 0.11 °C per cm of depth, to no lower than -22 °C
   (Fischer et al. 2002, Eq. 3.6, there from a base of -8 °C).
3. Snow is GAEZ v4's snow balance (Ch. 3): precipitation is snow when the
   day's maximum is below 0 °C; it melts at 5.5 mm per °C of maximum above 0,
   and sublimates at 0.1 (mean below 0 °C) or 0.2 (above) of reference
   evapotranspiration once the maximum is above 0 °C. GAEZ gives 0.2 for means
   from 0 to 5 °C and is silent above; 0.2 is used there too. Water depth
   becomes snow depth at 0.26 g/cm3, the mean bulk density of prairie snow,
   the snow class of the steppe and plains wheat belts, in Sturm et al. (2010,
   J. Hydrometeorology 11:1380, Table 3, test dataset); GAEZ does not give one.
4. Vernalization days accumulate over the dormant span plus 60 days at the
   Wang-Engel rate for the crop's cardinal temperatures; at most VD0 means no
   crop, and the factor is VD^5 / (VD50^5 + VD^5) (Appendix 4-4, Table A4-4.1).
5. After dormancy, each crop cycle (pre + post days, Table A4-1.3) is scored on
   heat units above 0 °C over its post-dormancy days: 1 in the optimum range,
   0.75 at the edge of the suitable range, 0 outside it (Ch. 4, "Accumulated
   temperature sum"). No post-dormancy day may average above 30 °C (L1 = 0,
   Table A4-3.2). The year must hold the whole cycle: pre days, the dormant
   span and post days. The best cycle counts.

The crop's own numbers (the 5 °C and 200 days, the -8 and -11 °C limits, the
60 days, the cardinal temperatures, VD0, VD100 and the cycles) are read from the
profile's winter_season block; the others are this module's constants.

The score is the smaller of the vernalization and heat factors. When the
profile judges water by GAEZ's crop water balance (crop_water.py), each cycle's
score is multiplied by its water factor, as GAEZ multiplies yield by fc2, and
the best cycle counts. The crop is sown pre days before the first day below
5 °C; through the dormant span the soil keeps its balance at the reference
crop's cold-day Kc (GAEZ v4 Table 3-4), and those days count in no crop stage
(ours: GAEZ does not say how its stages treat dormancy).

Monthly means become pseudo-daily values by linear interpolation between
mid-month days; GAEZ versions before v4 used quadratic splines for the same
step (Fischer et al. 2002). The tests are read from this seasonal curve, as
GAEZ's are: its temperature-profile classes are counted separately for the
"increasing" and "decreasing temperature trend" of the year (Appendix 4-3),
which only a seasonal curve has, and GAEZ v4 uses daily weather "in the water
balance calculations" (Ch. 1), not here. The limits above are therefore set
for the seasonal curve: applied to real days, the -8 to -11 °C limit would
fail Kansas in most winters, where hardened winter wheat survives. Single
cold snaps and heat waves are not seen. Other GAEZ tests (the rest of the
temperature profile) are not applied; the caveat says which matter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.agro_climatic import AgroClimatic, measure
from groundshift.core.envelope.crop_water import CropWater
from groundshift.core.envelope.daily import DAYS as _DAYS
from groundshift.core.envelope.daily import daily_weather, snow_day
from groundshift.core.envelope.daily import pseudo_daily as pseudo_daily  # re-exported
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate

# Fischer et al. 2002, Table 3.2: seasonality (warmest minus coldest month).
_OCEANIC_BELOW_C = 20.0
_CONTINENTAL_ABOVE_C = 35.0
# GAEZ v4 Table A4-3.2: no post-dormancy cycle day above 30 °C (L1a + L1b = 0).
_HOT_DAY_C = 30.0


def wang_engel(t: np.ndarray, tn: float, topt: float, tx: float) -> np.ndarray:
    """Wang & Engel's temperature response: 1 at topt, 0 at and beyond tn and tx."""
    alpha = np.log(2) / np.log((tx - tn) / (topt - tn))
    inside = (t > tn) & (t < tx)
    d = np.where(inside, t - tn, 0.0) ** alpha
    ref = (topt - tn) ** alpha
    return np.where(inside, np.clip((2 * d * ref - d * d) / (ref * ref), 0.0, None), 0.0)


def cold_kill_c(seasonality: np.ndarray, oceanic: float, continental: float) -> np.ndarray:
    """The lowest daily mean a dormant crop survives, °C, by continentality.

    seasonality: warmest minus coldest month, °C. The oceanic limit holds below
    20 °C, the continental above 35 °C, linear between.
    """
    return np.interp(seasonality, [_OCEANIC_BELOW_C, _CONTINENTAL_ABOVE_C], [oceanic, continental])


# Sturm et al. (2010), Table 3: prairie snow, test dataset mean bulk density.
_SNOW_DENSITY_G_CM3 = 0.26
# Fischer et al. (2002), Eq. 3.6: the limit falls 0.11 °C per cm of snow, to -22.
_KILL_C_PER_SNOW_CM = 0.11
_KILL_FLOOR_C = -22.0


def snow_balance(ta: np.ndarray, tx: np.ndarray, pr: np.ndarray, et0: np.ndarray) -> np.ndarray:
    """Snow water on the ground at the end of each day, mm (rows, days).

    GAEZ v4 Ch. 3: Sb_j = Sb_j-1 - Sm - ks * ETm + Psnow (daily.snow_day). Each row
    starts without snow: WinterSeason's rows start on the cell's warmest day.
    """
    sb = np.zeros(ta.shape[0])
    out = np.empty_like(ta, dtype="float64")
    for j in range(ta.shape[1]):
        sb, _, _ = snow_day(sb, ta[:, j], tx[:, j], pr[:, j], et0[:, j])
        out[:, j] = sb
    return out


def snow_kill_c(base_c: np.ndarray, snow_water_mm: np.ndarray) -> np.ndarray:
    """The kill limit under snow: 0.11 °C lower per cm, never below -22 °C."""
    # Snow depth, cm: water depth in cm (mm / 10) over the snow's bulk density, g/cm3.
    depth_cm = snow_water_mm / (10.0 * _SNOW_DENSITY_G_CM3)
    return np.maximum(base_c - _KILL_C_PER_SNOW_CM * depth_cm, _KILL_FLOOR_C)


@dataclass(frozen=True)
class WinterSeason:
    """GAEZ's test for one hibernating crop (the module's note).

    cold_kill_oceanic_c and cold_kill_continental_c: the kill limits, °C; tvn,
    tvopt, tvx: vernalization's cardinal temperatures, °C; vd0: the vernalization
    days at or below which there is no crop; vd100: full vernalization, days
    (VD50 is half of it); after_days: days after the winter that still vernalize;
    cycles: pre and post days and heat-unit limits (°C days: lowest, optimum low,
    optimum high, highest).
    """

    dormancy_below_c: float
    dormancy_max_days: int
    cold_kill_oceanic_c: float
    cold_kill_continental_c: float
    tvn: float
    tvopt: float
    tvx: float
    vd0: float
    vd100: float
    after_days: int
    cycles: tuple[tuple[int, int, tuple[float, float, float, float]], ...]
    water: CropWater | None = None
    wetness: AgroClimatic | None = None
    # GAEZ's thermal climates the crop is not grown in (Table A4-6.1), applied by
    # climate_envelope.py, which reads altitude.
    not_in: tuple[str, ...] = ()

    @classmethod
    def from_profile(
        cls, block: dict, water: CropWater | None = None, wetness: AgroClimatic | None = None
    ) -> WinterSeason:
        """From the profile's winter_season block; raises ValueError unless its method
        is 'gaez_winter'."""
        if block.get("method") != "gaez_winter":
            raise ValueError(
                f"winter_season: method '{block.get('method')}' is unknown; "
                "the method is 'gaez_winter'."
            )
        kill = block["cold_kill_c"]
        vern = block["vernalization"]
        cycles = tuple(
            (int(c["pre_days"]), int(c["post_days"]), tuple(float(v) for v in c["heat_units"]))
            for c in block["cycles"]
        )
        return cls(
            dormancy_below_c=float(block["dormancy_below_c"]),
            dormancy_max_days=int(block["dormancy_max_days"]),
            cold_kill_oceanic_c=float(kill["oceanic"]),
            cold_kill_continental_c=float(kill["continental"]),
            tvn=float(vern["tvn"]),
            tvopt=float(vern["tvopt"]),
            tvx=float(vern["tvx"]),
            vd0=float(vern["vd0"]),
            vd100=float(vern["vd100"]),
            after_days=int(vern["after_days"]),
            cycles=cycles,
            water=water,
            wetness=wetness,
            not_in=tuple(block.get("not_in") or ()),
        )

    @staticmethod
    def heat_factor(tsum: np.ndarray, limits: tuple[float, float, float, float]) -> np.ndarray:
        """Heat units' factor (Ch. 4, "Accumulated temperature sum"): 1 in the optimum
        range, 0.75 at the edges of the suitable range, linear between, 0 outside.

        tsum and limits (lowest, optimum low, optimum high, highest) in °C days.
        """
        lo, opt_lo, opt_hi, hi = limits
        rising = 0.75 + 0.25 * (tsum - lo) / (opt_lo - lo)
        falling = 0.75 + 0.25 * (hi - tsum) / (hi - opt_hi)
        factor = np.where(tsum < opt_lo, rising, np.where(tsum > opt_hi, falling, 1.0))
        return np.where((tsum < lo) | (tsum > hi), 0.0, factor)

    @property
    def _extra_days(self) -> int:
        # Days past the year that vernalization and the last cycle may reach.
        return max([self.after_days] + [post for _, post, _ in self.cycles])

    @property
    def cycle_names(self) -> tuple[str, ...]:
        """The cycles as GAEZ's tables name them: days before and after the winter."""
        return tuple(f"{pre}+{post}" for pre, post, _ in self.cycles)

    def score(self, climate: MonthlyClimate) -> xr.DataArray:
        """Each cell's best cycle, 0-1; NaN where a month of temperature, rainfall or
        ET0 is missing."""
        tavg = climate.tavg.transpose(..., "month")
        dims = [d for d in tavg.dims if d != "month"]
        weather, missing = daily_weather(climate)
        curves = {"ta": weather.ta, "tx": weather.tx, "pr": weather.pr, "et0": weather.et0}
        monthly = np.where(missing[:, None], 0.0, tavg.values.reshape(-1, 12))
        seasonality = monthly.max(axis=1) - monthly.min(axis=1)
        base_kill = cold_kill_c(seasonality, self.cold_kill_oceanic_c, self.cold_kill_continental_c)
        water = None
        if self.water is not None or self.wetness is not None:
            water = (weather, curves["ta"].argmax(axis=1))
        result = self._score_rows(*self._rows(curves), base_kill, water)
        result = np.where(missing, np.nan, result).reshape(tavg.shape[:-1])
        # Only the coordinates the climate has: tavg[d] would invent 0..n-1 for the rest.
        return xr.DataArray(
            result, dims=dims, coords={d: tavg[d] for d in dims if d in tavg.coords}
        )

    def _rows(self, curves: dict) -> tuple[np.ndarray, ...]:
        """Daily ta, tx, pr, et0 for each cell, (cells, days).

        Each row starts on the cell's warmest day, so the winter falls inside it,
        and runs a year plus the days vernalization and the cycles may reach."""
        length = _DAYS + self._extra_days
        warmest = curves["ta"].argmax(axis=1)
        doy = (warmest[:, None] + np.arange(length)[None, :]) % _DAYS
        return tuple(np.take_along_axis(curves[c], doy, axis=1) for c in ("ta", "tx", "pr", "et0"))

    def _score_rows(self, ta, tx, pr, et0, base_kill, water=None) -> np.ndarray:
        """Each row's score: 0 without a winter, or with more days of it than the crop
        rests through (point 1 above)."""
        count = (ta[:, :_DAYS] < self.dormancy_below_c).sum(axis=1)
        dormant = np.flatnonzero((count > 0) & (count <= self.dormancy_max_days))
        result = np.zeros(len(ta))
        if dormant.size:
            # Only cells with a dormancy can score; the rest are 0 and skip the work.
            rows = (a[dormant] for a in (ta, tx, pr, et0, base_kill))
            context = None
            if water is not None:
                weather, warmest = water
                local = weather.rows(dormant)
                reference = (self.water or self.wetness).soil.reference(local)
                wet = None if self.wetness is None else measure(local, reference)
                context = (local, reference, warmest[dormant], wet)
            result[dormant] = self._score_dormant(*rows, context)
        return result

    def _score_dormant(self, ta, tx, pr, et0, base_kill, water=None) -> np.ndarray:
        """Each row's best cycle, for rows that have a winter (points 2-5 above).

        water: the rows' daily weather, reference balance, warmest day and wetness,
        or None without water or wetness.
        """
        year = ta[:, :_DAYS]
        # The dormant span: from the first day below the dormancy limit to the last.
        cold = year < self.dormancy_below_c
        first = np.argmax(cold, axis=1)
        last = _DAYS - 1 - np.argmax(cold[:, ::-1], axis=1)
        span = last - first + 1

        # Cold kill: no dormancy day below the snow-adjusted limit (point 2).
        limit = snow_kill_c(base_kill[:, None], snow_balance(ta, tx, pr, et0)[:, :_DAYS])
        ok = ~(cold & (year < limit)).any(axis=1)

        # Vernalization over the dormant span and after_days beyond it (point 4).
        day = np.arange(ta.shape[1])[None, :]
        window = (day >= first[:, None]) & (day <= (last + self.after_days)[:, None])
        vd = (wang_engel(ta, self.tvn, self.tvopt, self.tvx) * window).sum(axis=1)
        ok &= vd > self.vd0
        vd50 = self.vd100 / 2
        vernalization = vd**5 / (vd50**5 + vd**5)

        best = np.zeros(len(ta))
        for pre, post, limits in self.cycles:
            in_cycle = (day > last[:, None]) & (day <= (last + post)[:, None])
            tsum = np.where(in_cycle & (ta > 0), ta, 0.0).sum(axis=1)
            cool = ~(in_cycle & (ta > _HOT_DAY_C)).any(axis=1)
            fits = pre + span + post <= _DAYS
            heat = np.where(cool & fits, self.heat_factor(tsum, limits), 0.0)
            cycle = np.where(ok, np.minimum(vernalization, heat), 0.0)
            if water is not None and self.water is not None:
                cycle = cycle * self._water_factor(water, cycle > 0, first, span, pre, post)
            if water is not None and self.wetness is not None:
                cycle = cycle * self.wetness.factor(water[3], f"{pre}+{post}")
            best = np.maximum(best, cycle)
        return best

    def _water_factor(self, water, live, first, span, pre, post) -> np.ndarray:
        """fc2 of each live cell's calendar: pre days, the dormant span, post days."""
        weather, reference, warmest, _ = water
        factor = np.ones(len(live))
        rows = np.flatnonzero(live)
        if not rows.size:
            return factor
        span = span[rows][:, None]
        cycle_kc, cycle_stage = self.water.calendar(pre + post)
        c = np.arange(pre + int(span.max()) + post)[None, :]
        dormant = (c >= pre) & (c < pre + span)
        after = c >= pre + span + post
        cycle_day = np.clip(np.where(c < pre, c, c - span), 0, pre + post - 1)
        kc = np.where(dormant, np.nan, np.where(after, 0.0, cycle_kc[cycle_day]))
        stage = np.where(dormant | after, -1, cycle_stage[cycle_day])
        sowing = (warmest[rows] + first[rows] - pre) % _DAYS
        factor[rows] = self.water.run(weather, reference, rows, sowing, kc, stage)
        return factor

    def calculator(self) -> Calculator:
        """The season as a Calculator: its score, definition and caveat."""
        cycles = ", ".join(f"{pre}+{post}" for pre, post, _ in self.cycles)
        definition = (
            "GAEZ v4 winter-crop test (FAO & IIASA 2021): days below "
            f"{self.dormancy_below_c:g} °C, at least one and at most {self.dormancy_max_days}, "
            f"each above {self.cold_kill_oceanic_c:g} to {self.cold_kill_continental_c:g} °C by "
            "continentality, lower under snow (0.11 °C per cm, to -22 °C; Fischer et al. 2002; "
            "snow from GAEZ's snow balance at 0.26 g/cm3, Sturm et al. 2010); vernalization "
            f"from days at {self.tvn:g} to {self.tvx:g} °C (optimum {self.tvopt:g}, full at "
            f"{self.vd100:g} days); then the best crop cycle ({cycles} days) by heat units above "
            f"0 °C after the winter, with no day above {_HOT_DAY_C:g} °C"
        )
        if self.not_in:
            definition += "; " + ", ".join(f"not in the {climate}" for climate in self.not_in)
        if self.water is not None:
            definition += f"; water: GAEZ v4 crop water balance, {self.water.name}"
        if self.wetness is not None:
            definition += (
                f"; wetness and frost: GAEZ v4 agro-climatic constraints, {self.wetness.crop}"
            )
        caveat = (
            "daily values are interpolated from monthly means, as GAEZ reads its temperature "
            "profile from the seasonal curve, so single cold snaps and heat waves are not seen; "
            "snow depth uses prairie snow's density, so deep maritime or alpine snow may be "
            "misjudged; GAEZ does not say how a winter broken by a mild month is placed, so "
            "dormancy is taken from the first cold day to the last"
        )
        return Calculator(self.score, definition, caveat)
