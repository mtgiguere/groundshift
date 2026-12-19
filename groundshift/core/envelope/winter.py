"""GAEZ's test for hibernating (winter) crops, on monthly climate.

Winter wheat is sown in autumn, rests through a winter below 5 °C, needs that
cold to flower (vernalization), and finishes in spring and early summer.
FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en), tests
it like this, and this module follows it:

1. Dormancy is the winter run of days with mean temperature below 5 °C. It
   must exist, be one run, and last at most 200 days (Ch. 4; Appendix 4-3).
2. On dormancy days the mean temperature must stay above a minimum "between
   -8°C and -11°C depending on severity of continentality" (Table A4-3.2
   note). Continentality is the difference between the warmest and coldest
   month: oceanic below 20 °C, continental above 35 (Fischer et al. 2002,
   IIASA RR-02-002, Table 3.2). Between the two the limit is interpolated
   linearly; GAEZ does not say how, so that line is ours.
3. Vernalization days accumulate over dormancy plus 60 days at the Wang-Engel
   rate for the crop's cardinal temperatures; at most VD0 means no crop, and
   the factor is VD^5 / (VD50^5 + VD^5) (Appendix 4-4, Table A4-4.1).
4. After dormancy, each crop cycle (pre + post days, Table A4-1.3) is scored on
   heat units above 0 °C over its post-dormancy days: 1 in the optimum range,
   0.75 at the edge of the suitable range, 0 outside it (Ch. 4, "Accumulated
   temperature sum"). No post-dormancy day may average above 30 °C (L1 = 0,
   Table A4-3.2). The year must hold the whole cycle: dormancy plus pre plus
   post days. The best cycle counts.

The score is the smaller of the vernalization and heat factors. Monthly means
become pseudo-daily values by linear interpolation between mid-month days;
GAEZ versions before v4 used quadratic splines for the same step (Fischer et
al. 2002), and v4 moved to daily data because pseudo-daily values hide
extremes. Other GAEZ tests (the rest of the temperature profile, snow cover)
are not applied; the caveat says which matter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from groundshift.core.envelope.monthly import Calculator, MonthlyClimate

_DAYS = 365
# 0-based day of the 15th of each month in a 365-day year.
_MID_MONTH = np.array([14, 44, 73, 104, 134, 165, 195, 226, 257, 287, 318, 348])
# Fischer et al. 2002, Table 3.2: seasonality (warmest minus coldest month).
_OCEANIC_BELOW_C = 20.0
_CONTINENTAL_ABOVE_C = 35.0
# GAEZ v4 Table A4-3.2: no post-dormancy cycle day above 30 °C (L1a + L1b = 0).
_HOT_DAY_C = 30.0


def _interpolation_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    day = np.arange(_DAYS)
    nodes = np.concatenate([_MID_MONTH - _DAYS, _MID_MONTH, _MID_MONTH + _DAYS])
    months = np.tile(np.arange(12), 3)
    hi = np.searchsorted(nodes, day, side="right")
    lo = hi - 1
    w = (day - nodes[lo]) / (nodes[hi] - nodes[lo])
    return months[lo], months[hi], w


_LO, _HI, _W = _interpolation_weights()


def pseudo_daily(monthly: np.ndarray) -> np.ndarray:
    """365 daily values from 12 monthly means (last axis), linear between mid-months."""
    return monthly[..., _LO] * (1 - _W) + monthly[..., _HI] * _W


def wang_engel(t: np.ndarray, tn: float, topt: float, tx: float) -> np.ndarray:
    """Wang & Engel's temperature response: 1 at topt, 0 at and beyond tn and tx."""
    alpha = np.log(2) / np.log((tx - tn) / (topt - tn))
    inside = (t > tn) & (t < tx)
    d = np.where(inside, t - tn, 0.0) ** alpha
    ref = (topt - tn) ** alpha
    return np.where(inside, np.clip((2 * d * ref - d * d) / (ref * ref), 0.0, None), 0.0)


def cold_kill_c(seasonality: np.ndarray, oceanic: float, continental: float) -> np.ndarray:
    """The lowest daily mean a dormant crop survives, by continentality."""
    return np.interp(seasonality, [_OCEANIC_BELOW_C, _CONTINENTAL_ABOVE_C], [oceanic, continental])


@dataclass(frozen=True)
class WinterSeason:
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

    @classmethod
    def from_profile(cls, block: dict) -> WinterSeason:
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
        )

    @staticmethod
    def heat_factor(tsum: np.ndarray, limits: tuple[float, float, float, float]) -> np.ndarray:
        lo, opt_lo, opt_hi, hi = limits
        rising = 0.75 + 0.25 * (tsum - lo) / (opt_lo - lo)
        falling = 0.75 + 0.25 * (hi - tsum) / (hi - opt_hi)
        factor = np.where(tsum < opt_lo, rising, np.where(tsum > opt_hi, falling, 1.0))
        return np.where((tsum < lo) | (tsum > hi), 0.0, factor)

    def score(self, climate: MonthlyClimate) -> xr.DataArray:
        tavg = climate.tavg.transpose(..., "month")
        monthly = tavg.values
        flat = monthly.reshape(-1, 12)
        missing = np.isnan(flat).any(axis=1)
        flat = np.where(missing[:, None], 0.0, flat)

        ta = pseudo_daily(flat)
        cold = ta < self.dormancy_below_c
        starts = cold & ~np.roll(cold, 1, axis=1)
        length = cold.sum(axis=1)
        ok = (starts.sum(axis=1) == 1) & (length <= self.dormancy_max_days)

        offset = (np.arange(_DAYS) - np.argmax(starts, axis=1)[:, None]) % _DAYS
        dormant = offset < length[:, None]
        coldest = np.where(dormant, ta, np.inf).min(axis=1)
        limit = cold_kill_c(
            flat.max(axis=1) - flat.min(axis=1),
            self.cold_kill_oceanic_c,
            self.cold_kill_continental_c,
        )
        ok &= coldest >= limit

        window = offset < (length + self.after_days)[:, None]
        vd = (wang_engel(ta, self.tvn, self.tvopt, self.tvx) * window).sum(axis=1)
        ok &= vd > self.vd0
        vd50 = self.vd100 / 2
        vernalization = vd**5 / (vd50**5 + vd**5)

        heat = np.zeros(len(flat))
        for pre, post, limits in self.cycles:
            in_cycle = (offset >= length[:, None]) & (offset < (length + post)[:, None])
            tsum = np.where(in_cycle & (ta > 0), ta, 0.0).sum(axis=1)
            cool = ~(in_cycle & (ta > _HOT_DAY_C)).any(axis=1)
            fits = _DAYS - length >= pre + post
            heat = np.maximum(heat, np.where(cool & fits, self.heat_factor(tsum, limits), 0.0))

        result = np.where(ok, np.minimum(vernalization, heat), 0.0)
        result = np.where(missing, np.nan, result).reshape(monthly.shape[:-1])
        dims = [d for d in tavg.dims if d != "month"]
        return xr.DataArray(result, dims=dims, coords={d: tavg[d] for d in dims})

    def calculator(self) -> Calculator:
        cycles = ", ".join(f"{pre}+{post}" for pre, post, _ in self.cycles)
        definition = (
            "GAEZ v4 winter-crop test (FAO & IIASA 2021): a single winter of days below "
            f"{self.dormancy_below_c:g} °C, at most {self.dormancy_max_days} days, whose coldest "
            f"day stays above {self.cold_kill_oceanic_c:g} to {self.cold_kill_continental_c:g} °C "
            f"by continentality; vernalization from days at {self.tvn:g} to {self.tvx:g} °C "
            f"(optimum {self.tvopt:g}, full at {self.vd100:g} days); then the best crop cycle "
            f"({cycles} days) by heat units above 0 °C after the winter, with no day above "
            f"{_HOT_DAY_C:g} °C"
        )
        caveat = (
            "daily values are interpolated from monthly means, which smooths out cold spells "
            "(winter kill may be missed), and snow cover, which lets the crop survive colder "
            "winters (to -22 °C under deep snow, Fischer et al. 2002), is not modelled, so "
            "snowy continental winters may be rated too harsh"
        )
        return Calculator(self.score, definition, caveat)
