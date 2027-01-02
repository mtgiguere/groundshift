"""GAEZ v4 temperature-profile seasons (core/envelope/gaez_profile.py).

FAO & IIASA (2021), GAEZ v4 Model Documentation, doi:10.4060/cb4744en:
temperature profile classes (Table A4-3.1), the constraint functions (Appendix
4-3, Figure A4-3.1), and the constraints and crop types of wheat (Table A4-3.3
and A4-6.1 in GAEZv4_Appendices.xlsx). Sub-tropical wheat is the example.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.gaez_profile import (
    ANNUAL_MEAN,
    COLDEST_MONTH,
    EIGHTH_WARMEST,
    FOURTH_WARMEST,
    THERMAL_CLIMATES,
    WARMEST_MONTH,
    MonthStats,
    ProfileSeason,
    class_days,
    in_thermal_climate,
    type_a,
    type_b,
)
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.winter import pseudo_daily
from tests.unit.core.envelope.climate_factory import one_cell_climate

# Sub-tropical wheat, GAEZ v4 Tables A4-3.3 and A4-6.1.
SUBTROPICAL_WHEAT = {
    "method": "gaez_profile",
    "name": "sub-tropical wheat",
    "trend": "downward",
    "lgpt5_min_days": 365,
    "not_in": ["tropical lowland"],
    "cycles": [
        {"days": 105, "heat_units": [1400, 1500, 2050, 2300]},
        {"days": 120, "heat_units": [1500, 1600, 2200, 2500]},
        {"days": 135, "heat_units": [1600, 1700, 2350, 2700]},
        {"days": 150, "heat_units": [1700, 1800, 2500, 2900]},
    ],
    "constraints": [
        {"days_in": ["L6a", "L6b"], "at_most": [0.333, 0.5, 0.5]},
        {"days_in": ["L6a", "L5a", "L4a", "L4b", "L5b", "L6b"], "at_least": [0.333, 0.167, 0.167]},
        {"days_in": ["L2a", "L2b"], "at_most": [0.333, 0.4, 0.4]},
        {"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]},
    ],
}

# Monthly means, January first.
_SANLIURFA = [5.4, 7, 11, 16, 22, 28, 32, 31, 26, 19, 12, 7]  # southern Anatolian lowland
_KANSAS = [-1, 2, 7, 13, 18, 24, 27, 26, 21, 14, 6, 0]  # a month below 5 °C
_CONGO = [25] * 12  # no cool season
_CAIRO = [14, 15, 18, 21, 25, 27, 28, 28, 26, 24, 19, 15]


def _climate(tavg, y=30.0, tmin=None):
    tavg = np.asarray(tavg, dtype="float64")
    tmin = tavg - 5 if tmin is None else np.asarray(tmin, dtype="float64")
    return one_cell_climate(tmin=tmin, tmax=2 * tavg - tmin, prec=50.0, y=y)


def _score(tavg, block=SUBTROPICAL_WHEAT):
    return float(ProfileSeason.from_profile(block).score(_climate(tavg)).squeeze())


class TestClasses:
    def test_days_fall_in_5_degree_classes_split_by_the_temperature_trend(self):
        # Table A4-3.1: L1 above 30 °C ... L9 below -5 °C; "a" while warming,
        # "b" while cooling. A class holds its upper bound: 10.0 is in L6 (5-10].
        ta = np.array([[4.0, 10.0, 12.0, 31.0, 26.0, 10.0, 5.0]])
        warming = np.array([[True, True, True, True, False, False, False]])
        days = class_days(ta, warming)
        assert days["L7a"][0].tolist() == [1, 0, 0, 0, 0, 0, 0]
        assert days["L6a"][0].tolist() == [0, 1, 0, 0, 0, 0, 0]
        assert days["L5a"][0].tolist() == [0, 0, 1, 0, 0, 0, 0]
        assert days["L1a"][0].tolist() == [0, 0, 0, 1, 0, 0, 0]
        assert days["L2b"][0].tolist() == [0, 0, 0, 0, 1, 0, 0]
        assert days["L6b"][0].tolist() == [0, 0, 0, 0, 0, 1, 0]
        assert days["L7b"][0].tolist() == [0, 0, 0, 0, 0, 0, 1]


class TestTypeB:
    """GAEZ v4 Figure A4-3.1, Type B: 1 at the optimum threshold, 0.75 at the
    sub-optimum, the same line beyond, 0 past the not-suitable threshold."""

    def test_at_most(self):
        v = np.array([10.0, 20.0, 30.0, 40.0, 41.0])
        np.testing.assert_allclose(type_b(v, 20, 40, 60, at_most=True), [1, 1, 0.875, 0.75, 0.7375])
        # Not suitable at the sub-optimum: cut off beyond it.
        np.testing.assert_allclose(type_b(v, 20, 40, 40, at_most=True), [1, 1, 0.875, 0.75, 0])

    def test_at_least(self):
        v = np.array([50.0, 40.0, 30.0, 20.0, 10.0])
        np.testing.assert_allclose(type_b(v, 40, 20, 20, at_most=False), [1, 1, 0.875, 0.75, 0])

    def test_all_three_the_same_is_yes_or_no(self):
        np.testing.assert_allclose(type_b(np.array([0.0, 1.0]), 0, 0, 0, at_most=True), [1, 0])

    def test_no_not_suitable_threshold_never_cuts_off(self):
        # "n.a.": the line runs on, to no lower than 0.
        np.testing.assert_allclose(type_b(np.array([0.0, 160.0]), 20, 40, None, at_most=True),
                                   [1, 0])  # fmt: skip


class TestTypeA:
    """GAEZ v4 Figure A4-3.1, Type A: 1 at the optimum threshold, 0.75 at the
    sub-optimum, 0 at the not-suitable threshold, straight lines between."""

    def test_gaezs_sugarcane_example(self):
        # Ch. 4, "Combining temperature related constraints": a temperature sum of
        # at least 6750 (optimum), 6000 (sub-optimum), 5700 (not suitable); 6250
        # scores 0.833, 5800 scores 0.250.
        v = np.array([7000.0, 6750.0, 6250.0, 6000.0, 5800.0, 5700.0, 5000.0])
        np.testing.assert_allclose(
            type_a(v, 6750, 6000, 5700, at_most=False),
            [1, 1, 0.75 + 0.25 * 250 / 750, 0.75, 0.25, 0, 0],
        )

    def test_at_most(self):
        # Cocoa's RHavg at most 0.85 / 0.9 / 0.9 (Table A4-3.10).
        v = np.array([0.80, 0.85, 0.875, 0.90, 0.91])
        np.testing.assert_allclose(type_a(v, 0.85, 0.9, 0.9, at_most=True), [1, 1, 0.875, 0.75, 0])

    def test_one_threshold_for_optimum_and_sub_optimum_is_a_step_to_the_lower_line(self):
        v = np.array([0.5, 0.6, 0.65, 0.7, 0.8])
        np.testing.assert_allclose(
            type_a(v, 0.7, 0.7, 0.6, at_most=False), [0, 0, 0.375, 1, 1], atol=1e-12
        )

    def test_missing_stays_missing(self):
        assert np.isnan(type_a(np.array([np.nan]), 0.7, 0.6, 0.6, at_most=False)[0])


class TestSubtropicalWheat:
    def test_a_mild_winter_without_a_day_below_5_c_suits_it(self):
        # Sown as it cools in autumn, grown through a January of 5.4 °C.
        assert _score(_SANLIURFA) > 0.99

    def test_a_winter_with_days_below_5_c_does_not(self):
        # LGPT05 >= 365 (Table A4-3.3): sub-tropical wheat needs no day below 5 °C.
        assert _score(_KANSAS) == 0.0

    def test_one_month_below_5_c_rules_it_out_however_good_the_rest(self):
        # The same climate scores without the LGPT05 rule: only the rule decides.
        cold_january = [4.0, *_SANLIURFA[1:]]
        assert _score(cold_january) == 0.0
        assert _score(cold_january, {**SUBTROPICAL_WHEAT, "lgpt5_min_days": None}) > 0.9

    def test_heat_units_are_the_sum_of_the_cycles_mean_temperatures(self):
        # GAEZ v4 Ch. 4: "sum of mean daily temperatures calculated from a base
        # temperature of 0⁰C". A year-long cycle in a climate always above 5 °C.
        tavg = np.array(_CAIRO, dtype=float)
        total = float(pseudo_daily(tavg).sum())
        any_type = {
            **SUBTROPICAL_WHEAT,
            "trend": None,
            "constraints": [],
            "cycles": [{"days": 365, "heat_units": [total - 2, total - 1, total + 1, total + 2]}],
        }
        assert _score(tavg, any_type) == 1.0
        above = [total + 1, total + 2, total + 3, total + 4]
        assert _score(tavg, {**any_type, "cycles": [{"days": 365, "heat_units": above}]}) == 0.0

    def test_no_cool_season_scores_zero(self):
        # Days at 5-20 °C must be at least a sixth of the cycle.
        assert _score(_CONGO) == 0.0

    def test_a_day_above_30_c_in_the_cycle_rules_a_calendar_out(self):
        # Every calendar of at least 105 days from an autumn start meets a day above 30 °C.
        hot = [22, 24, 27, 31, 34, 36, 37, 37, 35, 32, 28, 24]
        assert _score(hot) == 0.0
        assert _score(_CAIRO) > 0.99

    def test_the_season_must_start_as_temperatures_fall(self):
        # A fast spring rise to 29 °C and a slow autumn fall: only calendars
        # started as it cools fit. "T trend downward" allows them, "upward" not.
        fast_spring = [7, 18, 28, 29, 29, 28, 27, 25, 21, 17, 13, 9]
        assert _score(fast_spring) > 0.99
        assert _score(fast_spring, {**SUBTROPICAL_WHEAT, "trend": "upward"}) == 0.0

    def test_heat_units_outside_every_cycles_range_score_zero(self):
        # A cool, even climate: 150 days at 10.5 °C is 1575 degree-days, below the
        # 150-day range (1700); shorter cycles fall shorter still.
        assert _score([10.5] * 12) == 0.0

    def test_a_constraint_counts_the_cycles_days_in_its_classes(self):
        # An even 7.5 °C: every day of every cycle is in L6 (5-10 °C), falling (a
        # flat curve counts as falling). At most 0.9 of the cycle is optimum and
        # 1.1 sub-optimum, so a whole cycle scores 1 - 0.25 * 0.1 / 0.2 = 0.875.
        one_rule = {
            **SUBTROPICAL_WHEAT,
            "trend": None,
            "cycles": [{"days": 120, "heat_units": [0, 1, 1e6, 1e7]}],
            "constraints": [{"days_in": ["L6a", "L6b"], "at_most": [0.9, 1.1, None]}],
        }
        assert _score([7.5] * 12, one_rule) == pytest.approx(0.875)
        rising_only = {**one_rule, "constraints": [{"days_in": ["L6a"], "at_most": [0, 0, 0]}]}
        assert _score([7.5] * 12, rising_only) == 1.0

    def test_missing_climate_stays_missing(self):
        climate = _climate(_SANLIURFA)
        climate = MonthlyClimate(climate.tmin.where(False), climate.tmax, climate.prec)
        result = ProfileSeason.from_profile(SUBTROPICAL_WHEAT).score(climate)
        assert np.isnan(float(result.squeeze()))

    def test_cells_are_scored_independently(self):
        tavg = np.stack([_SANLIURFA, _KANSAS], axis=1).reshape(12, 1, 2)
        grid = lambda v: xr.DataArray(  # noqa: E731
            v, dims=("month", "y", "x"),
            coords={"month": np.arange(1, 13), "y": [30.0], "x": [0.0, 1.0]},
        )  # fmt: skip
        climate = MonthlyClimate(grid(tavg - 5), grid(tavg + 5), grid(np.full((12, 1, 2), 50.0)))
        result = ProfileSeason.from_profile(SUBTROPICAL_WHEAT).score(climate)
        assert result.values[0, 0] > 0.99 and result.values[0, 1] == 0.0

    def test_the_definition_and_caveat_say_what_is_scored(self):
        calc = ProfileSeason.from_profile(SUBTROPICAL_WHEAT).calculator()
        assert "sub-tropical wheat" in calc.definition and "GAEZ v4" in calc.definition
        assert "105" in calc.definition and "150" in calc.definition
        assert "not in the tropical lowland" in calc.definition
        assert "monthly means" in calc.caveat

    def test_the_method_must_be_named(self):
        with pytest.raises(ValueError, match="gaez_profile"):
            ProfileSeason.from_profile({**SUBTROPICAL_WHEAT, "method": "other"})


# Any type: every calendar passes but for the rule under test.
_ANY_TYPE = {
    **SUBTROPICAL_WHEAT,
    "trend": None,
    "lgpt5_min_days": None,
    "constraints": [],
    "cycles": [{"days": 120, "heat_units": [0, 1, 1e6, 1e7]}],
}


class TestTemperatureGrowingPeriod:
    # GAEZ v4 Ch. 4: crop cycles "are matched with LGPt5", and the hibernating
    # crops "are the only annual crop/LUTs considered for cultivation at daily
    # average temperatures <5C". About 152 days above 5 °C, late April to late
    # September.
    _SHORT_SUMMER = [-10, -8, -3, 2, 8, 13, 15, 13, 8, 2, -4, -8]

    def test_a_cycle_that_fits_in_the_days_above_5_c_is_scored(self):
        assert _score(self._SHORT_SUMMER, _ANY_TYPE) == 1.0

    def test_a_cycle_that_reaches_a_day_at_5_c_or_below_is_not(self):
        too_long = {**_ANY_TYPE, "cycles": [{"days": 160, "heat_units": [0, 1, 1e6, 1e7]}]}
        assert _score(self._SHORT_SUMMER, too_long) == 0.0


class TestDaysWithACoolMinimum:
    # Tropical wheat (Table A4-3.3): NDN16 at least 120 days (optimum), 10
    # (sub-optimum) and 10 (not suitable); NDN16 is the "Number of days with
    # minimum daily temperature < 16°C" (Appendix 4-3). An even 22 °C mean.
    _NDN16 = {**_ANY_TYPE, "min_temp_days": {"below_c": 16, "at_least": [120, 10, 10]}}
    _MEAN = [22.0] * 12

    def _score(self, tmin):
        season = ProfileSeason.from_profile(self._NDN16)
        return float(season.score(_climate(self._MEAN, tmin=tmin)).squeeze())

    def test_a_year_of_cool_minimums_is_optimum(self):
        assert self._score([14.0] * 12) == 1.0

    def test_a_year_without_one_is_not_suitable(self):
        assert self._score([17.0] * 12) == 0.0

    def test_the_days_are_counted_over_the_year_not_the_cycle(self):
        # A 100-day cycle holds fewer than 120 days, yet a year of cool
        # minimums is optimum: the count is the year's, as LGPT05 beside it.
        short = {**self._NDN16, "cycles": [{"days": 100, "heat_units": [0, 1, 1e6, 1e7]}]}
        season = ProfileSeason.from_profile(short)
        assert float(season.score(_climate(self._MEAN, tmin=[14.0] * 12)).squeeze()) == 1.0

    def test_between_the_thresholds_the_type_b_line_scores_it(self):
        # Two cool months: some 60 days below 16 °C on the seasonal curve.
        tmin = [14.0, 14.0] + [18.0] * 10
        days = int((pseudo_daily(np.array(tmin)) < 16.0).sum())
        assert 10 < days < 120
        assert self._score(tmin) == pytest.approx(0.75 + 0.25 * (days - 10) / 110)

    def test_the_definition_names_the_count(self):
        calc = ProfileSeason.from_profile(self._NDN16).calculator()
        assert "at least 120 days a year with a minimum below 16 °C" in calc.definition


class TestThermalClimates:
    """GAEZ v4 Table 3-1, from monthly means corrected to sea level at 0.55 °C per
    100 m: the tropics have every month above 18 °C, their lowland an actual annual
    mean above 20 °C ("warm in tropical zones", Ch. 3), their highland not; the
    subtropics every month above 5 °C and 8 or more above 10 °C; the temperate zone
    4 or more months above 10 °C, the boreal 1-3, the arctic none. Table 3-1 leaves
    out a cool, mild year (every month above 5 °C, 4-7 above 10 °C); it is temperate,
    as PyAEZ (FAO & GIC-AIT) classes it."""

    @staticmethod
    def _stats(*months, altitude=0.0):
        """MonthStats and altitude for cells given by their 12 monthly means."""
        m = np.array(months, dtype=float)
        s = np.sort(m, axis=1)
        stats = MonthStats(
            coldest=s[:, 0], eighth_warmest=s[:, -8], fourth_warmest=s[:, -4],
            warmest=s[:, -1], annual_mean=m.mean(axis=1),
        )  # fmt: skip
        return stats, np.full(len(m), altitude)

    def test_the_tropics_are_split_by_the_actual_annual_mean(self):
        stats = MonthStats(
            coldest=np.array([25.0, 15.0, 15.0, 10.0, 19.0, 19.0, 17.9]),
            eighth_warmest=np.full(7, 30.0), fourth_warmest=np.full(7, 30.0),
            warmest=np.full(7, 30.0),
            annual_mean=np.array([27.0, 22.0, 17.0, 14.0, 20.0, 20.5, 25.0]),
        )  # fmt: skip
        altitude = np.array([0.0, 0.0, 1000.0, 1400.0, 0.0, 0.0, 0.0])
        # 15 + 5.5 = 20.5 > 18: tropical, and highland at 17 °C; 10 + 7.7 = 17.7: not
        # tropical. 22 °C at sea level with a 15 °C month is not tropical either, nor
        # a 17.9 °C month. A 20 °C annual mean is highland; 20.5, lowland.
        lowland = in_thermal_climate("tropical lowland", stats, altitude)
        highland = in_thermal_climate("tropical highland", stats, altitude)
        assert lowland.tolist() == [True, False, False, False, False, True, False]
        assert highland.tolist() == [False, False, True, False, True, False, False]

    @pytest.mark.parametrize(
        ("months", "altitude", "climate"),
        [
            # Sanliurfa: coldest 5.4 °C, ten months above 10 °C.
            (_SANLIURFA, 0.0, "subtropics"),
            # Iowa: January -8 °C, May-September above 10 °C.
            ((-8, -5, 2, 10, 16, 21, 24, 22, 18, 11, 3, -4), 0.0, "temperate"),
            # A cool, mild year: every month above 5 °C, six above 10 °C.
            ((6, 6, 7, 8, 11, 13, 15, 15, 13, 11, 8, 7), 0.0, "temperate"),
            # Three months above 10 °C.
            ((-20, -18, -10, -2, 5, 12, 15, 13, 6, -2, -12, -18), 0.0, "boreal"),
            # No month above 10 °C.
            ((-30, -28, -25, -15, -5, 3, 8, 6, 0, -10, -22, -28), 0.0, "arctic"),
            # The Ethiopian highlands at 2,500 m: 14-17 °C, 27.75-30.75 at sea level.
            ((15, 16, 17, 17, 17, 16, 14, 14, 15, 15, 15, 15), 2500.0, "tropical highland"),
        ],
    )
    def test_each_cell_falls_in_one_thermal_climate(self, months, altitude, climate):
        stats, alt = self._stats(months, altitude=altitude)
        found = [c for c in THERMAL_CLIMATES if in_thermal_climate(c, stats, alt)[0]]
        assert found == [climate]

    @pytest.mark.parametrize("climate", ["tropical lowland", "subtropics", "arctic"])
    def test_a_cell_without_altitude_or_temperature_is_in_no_climate(self, climate):
        # Unknown is not arctic: a comparison with NaN is false, which would leave
        # such a cell outside every other climate.
        stats, alt = self._stats([25.0] * 12, [25.0] * 12)
        alt[0] = np.nan
        stats.coldest[1] = np.nan
        assert in_thermal_climate(climate, stats, alt).tolist() == [False, False]

    def test_an_unknown_climate_is_refused(self):
        stats, alt = self._stats(_SANLIURFA)
        with pytest.raises(ValueError, match="tropical lowland"):
            in_thermal_climate("polar", stats, alt)

    def test_the_month_statistics_come_from_the_monthly_means(self):
        climate = _climate(_SANLIURFA)
        assert float(COLDEST_MONTH.compute(climate).squeeze()) == pytest.approx(5.4)
        assert float(ANNUAL_MEAN.compute(climate).squeeze()) == pytest.approx(216.4 / 12)
        ranked = sorted(_SANLIURFA)
        assert float(WARMEST_MONTH.compute(climate).squeeze()) == pytest.approx(ranked[-1])
        assert float(FOURTH_WARMEST.compute(climate).squeeze()) == pytest.approx(ranked[-4])
        assert float(EIGHTH_WARMEST.compute(climate).squeeze()) == pytest.approx(ranked[-8])

    def test_pseudo_daily_values_are_the_seasonal_curve(self):
        # The curve the profile is read from: mid-month days carry the month's mean.
        daily = pseudo_daily(np.array(_SANLIURFA, dtype=float))
        assert daily[14] == pytest.approx(5.4) and daily[195] == pytest.approx(32.0)
