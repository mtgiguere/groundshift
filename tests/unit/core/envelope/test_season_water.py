"""Each season judged on water too: GAEZ v4's crop water balance for its calendar.

A season's calendars are scored on temperature and water together, and the
best calendar counts, as GAEZ picks the crop calendar that gives the most
yield. Water combines with each season as its own source combines factors:
GAEZ's winter and sub-tropical seasons multiply (water-limited yield Ya =
Ym x fc2, GAEZ v4 Ch. 4), and Ecocrop's season takes the smaller of the two,
as Recocrop takes the worst of its factors.
"""

from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.crop_water import CropWater
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.gaez_profile import ProfileSeason, every_day
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.winter import WinterSeason, pseudo_daily
from tests.unit.core.envelope.test_crop_water import WATER_BALANCE
from tests.unit.core.envelope.test_gaez_profile import SUBTROPICAL_WHEAT
from tests.unit.core.envelope.test_winter import WINTER_WHEAT

SPRING = CropWater.from_profile(WATER_BALANCE, "spring wheat")
WINTER = CropWater.from_profile(WATER_BALANCE, "winter wheat")

ECOCROP_WHEAT = {
    "method": "ecocrop",
    "crop_cycle_days": {"min": 90, "max": 250},
    "mean_temp_c": {"viable_min": 5, "optimal_min": 15, "optimal_max": 23, "viable_max": 27},
}

_KANSAS = [-1, 2, 7, 13, 18, 24, 27, 26, 21, 14, 6, 0]
_SANLIURFA = [5.4, 7, 11, 16, 22, 28, 32, 31, 26, 19, 12, 7]
# Winter rain, dry summer: the Mediterranean pattern (mm a month).
_WINTER_RAIN = [90, 80, 70, 50, 20, 0, 0, 0, 0, 20, 50, 80]


def _climate(tavg, prec, y=37.0, spread=6.0):
    tavg = np.broadcast_to(np.asarray(tavg, dtype="float64"), 12)
    prec = np.broadcast_to(np.asarray(prec, dtype="float64"), 12)
    grid = lambda v: xr.DataArray(  # noqa: E731
        np.array(v).reshape(12, 1, 1),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [y], "x": [0.0]},
    )
    # ET0 by Hargreaves, as the expected values were worked out on it.
    climate = MonthlyClimate(tmin=grid(tavg - spread), tmax=grid(tavg + spread), prec=grid(prec))
    return climate.with_et0(hargreaves_monthly(climate))


def _value(season, climate) -> float:
    return float(season.score(climate).squeeze())


class _FixedWater:
    """A water factor that is the same for every calendar, to test how seasons use it."""

    def __init__(self, crop: CropWater, value: float) -> None:
        self._crop = crop
        self.value = value
        self.soil = crop.soil
        self.name = crop.name
        self.runs = []

    def calendar(self, length):
        return self._crop.calendar(length)

    def season_factor(self, weather, reference, cells, starts, length, needed=None):
        # As CropWater: calendars not needed are left at 1.
        out = np.full((len(cells), len(starts)), self.value)
        return out if needed is None else np.where(needed, out, 1.0)

    def run(self, weather, reference, rows, starts, kc, stage):
        self.runs.append((rows, starts, kc, stage))
        return np.full(len(rows), self.value)


# --- Ecocrop's planting window -------------------------------------------------


class TestEcocropSeason:
    def test_without_water_the_rains_do_not_matter(self):
        climate = _climate(18.0, [0, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0], y=8.0)
        assert _value(EcocropSeason.from_profile(ECOCROP_WHEAT), climate) == 1.0

    def test_a_season_in_the_rains_is_found(self):
        # Five wet months hold a 120-day season with the rains on either side.
        climate = _climate(18.0, [0, 0, 0, 0, 0, 200, 200, 200, 200, 200, 0, 0], y=8.0)
        season = EcocropSeason.from_profile(ECOCROP_WHEAT, water=SPRING)
        assert _value(season, climate) > 0.95

    def test_rain_in_the_hot_months_cannot_water_the_cool_ones(self):
        # Cool enough only November to March; rain only June to September.
        hot_summer = [18, 18, 18, 35, 35, 35, 35, 35, 35, 35, 18, 18]
        climate = _climate(hot_summer, [0, 0, 0, 0, 0, 200, 200, 200, 200, 0, 0, 0], y=8.0)
        assert _value(EcocropSeason.from_profile(ECOCROP_WHEAT), climate) == 1.0
        season = EcocropSeason.from_profile(ECOCROP_WHEAT, water=SPRING)
        assert _value(season, climate) < 0.1

    @pytest.mark.parametrize(("water", "expected"), [(0.8, 0.5), (0.3, 0.3)])
    def test_the_smaller_of_temperature_and_water_counts(self, water, expected):
        # 25 °C all year: every half-month scores (27 - 25) / (27 - 23) = 0.5.
        climate = _climate(25.0, 100.0)
        season = EcocropSeason.from_profile(ECOCROP_WHEAT, water=_FixedWater(SPRING, water))
        assert _value(season, climate) == pytest.approx(expected)

    def test_a_missing_cell_stays_missing(self):
        climate = _climate(18.0, 100.0)
        climate = replace(climate, prec=climate.prec.where(False))
        assert np.isnan(_value(EcocropSeason.from_profile(ECOCROP_WHEAT, water=SPRING), climate))

    def test_the_definition_names_the_water_balance(self):
        definition = EcocropSeason.from_profile(ECOCROP_WHEAT, water=SPRING).calculator().definition
        assert "water: GAEZ v4 crop water balance, spring wheat" in definition


# --- GAEZ's winter test --------------------------------------------------------


class TestWinterSeason:
    def test_a_wet_year_leaves_the_winter_score_as_it_was(self):
        # 300 mm a month is more than the crop's daily need on every day.
        climate = _climate(_KANSAS, 300.0, y=38.0)
        alone = _value(WinterSeason.from_profile(WINTER_WHEAT), climate)
        assert alone > 0.5
        watered = _value(WinterSeason.from_profile(WINTER_WHEAT, water=WINTER), climate)
        assert watered == pytest.approx(alone)

    def test_no_rain_means_no_winter_wheat(self):
        climate = _climate(_KANSAS, 0.0, y=38.0)
        assert _value(WinterSeason.from_profile(WINTER_WHEAT, water=WINTER), climate) == 0.0

    def test_the_winter_score_is_multiplied_by_the_water_factor(self):
        climate = _climate(_KANSAS, 50.0, y=38.0)
        alone = _value(WinterSeason.from_profile(WINTER_WHEAT), climate)
        season = WinterSeason.from_profile(WINTER_WHEAT, water=_FixedWater(WINTER, 0.8))
        assert _value(season, climate) == pytest.approx(0.8 * alone)

    def test_the_crop_is_sown_before_the_winter_and_dormant_days_count_in_no_stage(self):
        climate = _climate(_KANSAS, 50.0, y=38.0)
        water = _FixedWater(WINTER, 1.0)
        WinterSeason.from_profile(WINTER_WHEAT, water=water).score(climate)
        cycles = {c["pre_days"] + c["post_days"]: c["pre_days"] for c in WINTER_WHEAT["cycles"]}
        assert water.runs
        cold = (WinterSeason.from_profile(WINTER_WHEAT).dormancy_below_c,)
        daily = pseudo_daily(np.asarray(_KANSAS, dtype=float))
        for _, starts, kc, stage in water.runs:
            counted = int((stage[0] >= 0).sum())
            pre = cycles[counted]  # counted days are exactly pre_days + post_days
            assert np.isnan(kc[0]).sum() == (daily < cold[0]).sum()
            # The first day below 5 °C comes pre_days after sowing.
            first_cold = (starts[0] + pre) % 365
            assert daily[first_cold] < 5 <= daily[(first_cold - 1) % 365]

    def test_the_definition_names_the_water_balance(self):
        definition = WinterSeason.from_profile(WINTER_WHEAT, water=WINTER).calculator().definition
        assert "water: GAEZ v4 crop water balance, winter wheat" in definition


# --- GAEZ's sub-tropical wheat -------------------------------------------------


class TestSubtropicalSeason:
    def test_winter_rain_waters_wheat_sown_in_autumn(self):
        climate = _climate(_SANLIURFA, _WINTER_RAIN)
        alone = _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT), climate)
        watered = _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT, water=SPRING), climate)
        assert alone > 0.9
        assert 0.6 < watered <= alone

    def test_no_rain_means_no_sub_tropical_wheat(self):
        climate = _climate(_SANLIURFA, 0.0)
        assert _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT, water=SPRING), climate) == 0.0

    def test_a_cell_without_rainfall_is_missing(self):
        climate = _climate(_SANLIURFA, 50.0)
        climate = replace(climate, prec=climate.prec.where(False))
        season = ProfileSeason.from_profile(SUBTROPICAL_WHEAT, water=SPRING)
        assert np.isnan(_value(season, climate))

    def test_the_score_is_multiplied_by_the_water_factor(self):
        climate = _climate(_SANLIURFA, 50.0)
        alone = _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT), climate)
        season = ProfileSeason.from_profile(SUBTROPICAL_WHEAT, water=_FixedWater(SPRING, 0.5))
        assert _value(season, climate) == pytest.approx(0.5 * alone)

    def test_water_for_every_fifth_sowing_day_is_interpolated_between(self):
        grid = np.zeros((1, 73))
        grid[0, 1] = 1.0  # sowing day 5
        daily = every_day(grid)
        assert daily.shape == (1, 365)
        assert daily[0, [0, 3, 5, 7, 10]] == pytest.approx([0.0, 0.6, 1.0, 0.6, 0.0])
        grid[0, 72] = 1.0  # sowing day 360, next to day 0 across the new year
        assert every_day(grid)[0, 362] == pytest.approx(0.6)

    def test_the_definition_names_the_water_balance(self):
        definition = (
            ProfileSeason.from_profile(SUBTROPICAL_WHEAT, water=SPRING).calculator().definition
        )
        assert "water: GAEZ v4 crop water balance, spring wheat" in definition
