"""GAEZ v4's crop water balance: how much of its water need a rain-fed crop meets.

FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en), and
FAO-56 (Allen et al. 1998, Crop evapotranspiration, FAO Irrigation and
Drainage Paper 56), which GAEZ cites for these procedures:

1. The soil holds up to Wx mm of water plants can use (Wx = Sa x D). Each day
   it gains rain and snowmelt and loses actual evapotranspiration (ETa);
   water above Wx runs off or drains away (Ch. 3: Wb_j = min(Wb_j-1 + Sm_j +
   P_j - ETa_j, Wx)).
2. The crop's need is ETm = Kc x ET0. ETa = ETm while the day's rain covers it,
   or rain plus the soil water above Wr = Wx (1 - p) does; otherwise
   ETa = P + (Wb / Wr) x ETm (Ch. 3, "Actual evapotranspiration (ETa)").
   GAEZ's formula can exceed ETm just above Wr; ETa is capped at ETm (ours).
3. The depletion fraction p is FAO-56's for the crop (Table 22, at ETc 5
   mm/day), adjusted for the day's demand: p + 0.04 (5 - ETc), limited to 0.1
   to 0.8 (Table 22, footnote). GAEZ says p varies "depending on the crop and
   the level of potential evapotranspiration" but does not list its values.
4. Precipitation is snow below a 0 °C maximum and enters the soil as it melts
   (GAEZ v4 Ch. 3 snow balance; daily.snow_day).
5. Kc follows the crop stages (Ch. 4, Figure 4-2): Kc1 through the initial
   stage, rising to Kc3 through development, Kc3 through mid-season, falling
   to Kc5 through the late season. Stage lengths, Kc and the yield response
   factors Ky are GAEZ's (Table A4-2.1). GAEZ adapts Kc to local humidity and
   wind (FAO-56 Eq. 62); the monthly sources carry neither, so the tabulated
   values are used.
6. ETa and ETm are summed in each stage. The water-stress factor is
   fc2 = min(1 - KyT (1 - sum ETa / sum ETm), min over stages of
   1 - Ky_j (1 - TETa_j / TETm_j)) (Ch. 4, "Yield reduction due to water
   deficits"), limited to 0-1.
7. The crop starts with the water the soil holds on the day before sowing,
   from GAEZ's year-round reference balance (Ch. 3; Kc from Table 3-4), run
   until each year repeats the last. Table 3-4 holds Kc at 0.5 "until start of
   growing period", which GAEZ dates from the balance itself; that case is
   left out, so after a cold spell Kc rises from 0.5 to 1.0 over the first 30
   days above 5 °C (ours).

Each season (ecocrop.py, gaez_profile.py, winter.py) runs the balance over its
own calendars (CropWater.season_factor, CropWater.run); perennials and the
agro-climatic constraints read the reference balance alone (SoilWater.reference).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from groundshift.core.envelope.daily import DAYS, DailyWeather, snow_day

# FAO-56 Table 22 footnote: p = p_table + 0.04 (5 - ETc), limited to 0.1-0.8.
_P_PER_MM = 0.04
_P_AT_ETC_MM = 5.0
_P_LIMITS = (0.1, 0.8)
# GAEZ v4 Table 3-4: the reference crop's Kc.
_WARM_C = 5.0
_RAMP_FROM = 0.5
_RAMP_DAYS = 30
# The reference balance is run until a year's soil water repeats the last's to
# within this, mm, and for at most this many years (where snow never stops piling up).
# Both are Groundshift's choices; GAEZ does not say when its balance is steady.
_STEADY_MM = 0.01
_MAX_YEARS = 10
# Crop stages, GAEZ v4 Figure 4-2: D1, D2a, D2b, D3a, D3b, D4.
STAGES = 6


def cold_kc(ta: np.ndarray, tx: np.ndarray) -> np.ndarray:
    """The reference crop's Kc below 5 °C (GAEZ v4 Table 3-4): 0 under falling
    snow, 0.1 while it melts, 0.2 from 0 to 5 °C."""
    return np.where(ta <= 0.0, np.where(tx < 0.0, 0.0, 0.1), 0.2)


def reference_kc(ta: np.ndarray, tx: np.ndarray) -> np.ndarray:
    """The reference crop's Kc on each day (cells, 365), GAEZ v4 Table 3-4.

    1.0 where every day is at least 5 °C; elsewhere the cold-day values, and on
    days of 5 °C or more 0.5 rising to 1.0 over the first 30 days of the warm
    spell, then 1.0."""
    kc = np.empty_like(ta, dtype="float64")
    run = np.zeros(len(ta))
    # Two passes over the year, so a warm spell that began last year is counted.
    for j in range(2 * DAYS):
        d = j % DAYS
        warm = ta[:, d] >= _WARM_C
        run = np.where(warm, run + 1, 0)
        if j >= DAYS:
            ramp = _RAMP_FROM + (1 - _RAMP_FROM) * np.minimum(run - 1, _RAMP_DAYS) / _RAMP_DAYS
            kc[:, d] = np.where(warm, ramp, cold_kc(ta[:, d], tx[:, d]))
    year_round = (ta >= _WARM_C).all(axis=1)
    return np.where(year_round[:, None], 1.0, kc)


@dataclass(frozen=True)
class Balance:
    """Soil water and snow (mm) at the end of each day of the year, and the day's
    ETa and ETm (mm), (cells, 365)."""

    water: np.ndarray
    snow: np.ndarray
    eta: np.ndarray
    etm: np.ndarray

    def rows(self, index) -> Balance:
        """The same balance for a subset of rows."""
        return Balance(self.water[index], self.snow[index], self.eta[index], self.etm[index])


@dataclass(frozen=True)
class SoilWater:
    """The soil's store of plant-available water, and how freely it gives it up.

    capacity_mm: Wx, mm; depletion: p, the share of Wx used before the crop is
    stressed, at ETc 5 mm/day (point 3 above).
    """

    capacity_mm: float
    depletion: float

    def step(self, wb, sb, ta, tx, pr, et0, kc):
        """One day: soil water, snow, ETa and ETm (mm) for each row.

        From the day before's soil water wb and snow sb (mm), the day's mean and
        maximum temperature (°C), precipitation and ET0 (mm/day) and Kc.
        """
        sb, rain, melt = snow_day(sb, ta, tx, pr, et0)
        etm = kc * et0
        p = np.clip(self.depletion + _P_PER_MM * (_P_AT_ETC_MM - etm), *_P_LIMITS)
        wr = self.capacity_mm * (1 - p)
        # ETa (point 2 above): the whole need while the day's rain, or rain and the
        # soil water above Wr, covers it; else GAEZ's formula, capped at the need.
        easy = (rain >= etm) | (rain + wb - wr >= etm)
        short = np.minimum(rain + wb / wr * etm, etm)
        # The soil cannot give more than it holds.
        eta = np.minimum(np.where(easy, etm, short), rain + melt + wb)
        wb = np.clip(wb + melt + rain - eta, 0.0, self.capacity_mm)
        return wb, sb, eta, etm

    def run_year(
        self,
        weather: DailyWeather,
        water: np.ndarray,
        snow: np.ndarray,
        kc: np.ndarray | None = None,
    ) -> Balance:
        """A year of the balance from the given soil water and snow (mm, per row); Kc
        (cells, 365) is the reference crop's unless given."""
        if kc is None:
            kc = reference_kc(weather.ta, weather.tx)
        out = [np.empty_like(weather.ta, dtype="float64") for _ in range(4)]
        wb, sb = np.asarray(water, dtype="float64"), np.asarray(snow, dtype="float64")
        for d in range(DAYS):
            wb, sb, eta, etm = self.step(
                wb, sb, weather.ta[:, d], weather.tx[:, d], weather.pr[:, d],
                weather.et0[:, d], kc[:, d],
            )  # fmt: skip
            for a, v in zip(out, (wb, sb, eta, etm), strict=True):
                a[:, d] = v
        return Balance(*out)

    def reference(self, weather: DailyWeather) -> Balance:
        """GAEZ's year-round reference balance, run from an empty soil until a
        year repeats the last (or for ten years, where snow never stops piling up)."""
        kc = reference_kc(weather.ta, weather.tx)
        zeros = np.zeros(len(weather))
        year = self.run_year(weather, zeros, zeros, kc)
        for _ in range(_MAX_YEARS - 1):
            # Only last year's soil water is compared: let its snow, ETa and ETm go
            # before the next year is run (each a (cells, 365) grid).
            last_water, last_snow = year.water, year.snow[:, -1].copy()
            del year
            year = self.run_year(weather, last_water[:, -1], last_snow, kc)
            if np.abs(year.water - last_water).max(initial=0.0) < _STEADY_MM:
                break
        return year


@dataclass(frozen=True)
class CropWater:
    """One crop type's water need and its response to falling short (GAEZ v4 Table A4-2.1)."""

    name: str
    stages: tuple[float, ...]  # D1, D2a, D2b, D3a, D3b, D4 as fractions of the cycle
    kc: tuple[float, float, float]  # Kc1, Kc3, Kc5
    ky: tuple[float, ...]  # Ky1, Ky2a, Ky2b, Ky3a, Ky3b, Ky4
    ky_total: float
    soil: SoilWater

    @classmethod
    def from_profile(cls, block: dict, crop_type: str) -> CropWater:
        """One crop type from the profile's water_balance block; raises ValueError if
        the block does not list it."""
        types = block["crop_types"]
        if crop_type not in types:
            raise ValueError(
                f"water_balance: no crop type '{crop_type}'; the profile gives "
                f"{', '.join(sorted(types))}."
            )
        t = types[crop_type]
        return cls(
            name=crop_type,
            stages=tuple(float(v) / 100 for v in t["stages_pct"]),
            kc=tuple(float(v) for v in t["kc"]),
            ky=tuple(float(v) for v in t["ky"]),
            ky_total=float(t["ky_total"]),
            soil=SoilWater(float(block["soil_water_mm"]), float(block["depletion_fraction"])),
        )

    def calendar(self, length: int) -> tuple[np.ndarray, np.ndarray]:
        """Kc and the crop stage (0-5) of each day of a cycle, read at the day's middle."""
        t = np.arange(length) + 0.5
        # Rounded so float noise in the summed fractions does not move a stage's end.
        ends = np.round(np.cumsum(self.stages) * length, 9)
        stage = np.minimum(np.searchsorted(ends, t, side="right"), STAGES - 1)
        initial, developed, mid = ends[0], ends[2], ends[4]
        k1, k3, k5 = self.kc
        # A stage of no days divides by zero; its line is then never read.
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = k1 + (t - initial) / (developed - initial) * (k3 - k1)
            fall = k3 + (t - mid) / (length - mid) * (k5 - k3)
        kc = np.where(t < initial, k1, np.where(t < developed, rise, np.where(t < mid, k3, fall)))
        return kc, stage

    def factor(self, eta: np.ndarray, etm: np.ndarray) -> np.ndarray:
        """fc2 from ETa and ETm summed by stage, (rows, 6), 0-1. A stage, or a cycle,
        with no need counts as met."""
        with np.errstate(divide="ignore", invalid="ignore"):
            by_stage = np.where(etm > 0, eta / etm, 1.0)
            need = etm.sum(axis=1)
            whole = np.where(need > 0, eta.sum(axis=1) / need, 1.0)
        stage_factor = (1 - np.array(self.ky) * (1 - by_stage)).min(axis=1)
        total_factor = 1 - self.ky_total * (1 - whole)
        return np.clip(np.minimum(stage_factor, total_factor), 0.0, 1.0)

    def run(
        self,
        weather: DailyWeather,
        reference: Balance,
        rows: np.ndarray,
        starts: np.ndarray,
        kc: np.ndarray,
        stage: np.ndarray,
    ) -> np.ndarray:
        """fc2 of calendars: weather row, first day of the year (0-364), and each
        calendar day's Kc and stage, shared (days,) or per calendar (calendars, days).

        A NaN Kc is a dormant day (the reference crop's cold-day Kc); stage -1 is a
        day that counts in no stage. The soil starts as the reference left it."""
        n = len(rows)
        before = (starts - 1) % DAYS
        wb = reference.water[rows, before]
        sb = reference.snow[rows, before]
        eta_sum = np.zeros((n, STAGES))
        etm_sum = np.zeros((n, STAGES))
        index = np.arange(n)
        # Each day's weather by flat index into (cells, 365): one gather per
        # variable, not a two-axis fancy index. The arithmetic is unchanged.
        daily = (weather.ta, weather.tx, weather.pr, weather.et0)
        flat = [np.ascontiguousarray(a).reshape(-1) for a in daily]
        row_start = np.asarray(rows) * DAYS
        for t in range(kc.shape[-1]):
            at = row_start + (starts + t) % DAYS
            ta, tx, pr, et0 = (a.take(at) for a in flat)
            k = kc[t] if kc.ndim == 1 else kc[:, t]
            # Dormant days only: most calendars have none.
            dormant = np.isnan(k)
            if dormant.any():
                k = np.where(dormant, cold_kc(ta, tx), k)
            wb, sb, eta, etm = self.soil.step(wb, sb, ta, tx, pr, et0, k)
            s = stage[t] if stage.ndim == 1 else stage[:, t]
            if np.ndim(s) == 0:
                if s >= 0:
                    eta_sum[:, s] += eta
                    etm_sum[:, s] += etm
            else:
                on = s >= 0
                eta_sum[index[on], s[on]] += eta[on]
                etm_sum[index[on], s[on]] += etm[on]
        return self.factor(eta_sum, etm_sum)

    def season_factor(
        self,
        weather: DailyWeather,
        reference: Balance,
        cells: np.ndarray,
        starts,
        length: int,
        needed: np.ndarray | None = None,
    ) -> np.ndarray:
        """fc2 of a cycle of `length` days from each start day, for each cell:
        (cells, starts). With `needed` (cells, starts), only those calendars are run
        and the rest are left at 1, for callers whose temperature score is 0 there."""
        starts = np.asarray(starts)
        kc, stage = self.calendar(length)
        out = np.ones((len(cells), len(starts)))
        r, s = np.nonzero(np.ones(out.shape, bool) if needed is None else needed)
        if r.size:
            out[r, s] = self.run(weather, reference, np.asarray(cells)[r], starts[s], kc, stage)
        return out

    def describe(self) -> str:
        """The method, printed with every result."""
        return (
            "GAEZ v4 crop water balance (FAO & IIASA 2021, Ch. 3-4; Table A4-2.1): each "
            f"season's daily rain, snowmelt and soil water ({self.soil.capacity_mm:g} mm held; "
            f"depletion fraction {self.soil.depletion:g}, FAO-56 Table 22) against its crop "
            "type's need, Kc x ET0, scored by GAEZ's water-stress "
            "factor fc2; rain-fed relative yield, 1 = no loss to drought"
        )

    def caveat(self) -> str:
        """What the method cannot see, said with every result."""
        return (
            "rain is the month's total spread evenly over its days: in season the crop "
            "uses it more fully than real showers, part of which run off, so water stress "
            "may be underrated, and before sowing the soil seldom stores rain that a storm "
            "would leave, so the soil's size counts for less than it should; the soil "
            "holds a reference "
            f"{self.soil.capacity_mm:g} mm, as GAEZ's reference water balance does, whatever "
            "the real soil holds; crop coefficients "
            "are FAO-56's for a sub-humid climate, not adjusted for local humidity and wind"
        )
