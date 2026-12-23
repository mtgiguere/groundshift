"""GAEZ v4's test for hibernating (winter) crops, on monthly climate.

FAO & IIASA (2021), GAEZ v4 Model Documentation, doi:10.4060/cb4744en:
dormancy is the days below 5 °C, at most 200 (Ch. 4, Appendix 4-3); on those
days the mean temperature must stay above a minimum "between -8°C and -11°C
depending on severity of continentality" (Table A4-3.2 note), lowered under
snow (Fischer et al. 2002, IIASA RR-02-002, Eq. 3.6); vernalization days
accumulate over dormancy plus 60 days (Appendix 4-4, Table A4-4.1);
post-dormancy heat units must fall in the LUT's range (Appendix 4-1, Table
A4-1.3). Monthly means become pseudo-daily values, the seasonal curve GAEZ
reads its temperature profile from (Fischer et al. 2002; GAEZ v4 Appendix 4-3).
"""

from dataclasses import replace

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.winter import (
    WinterSeason,
    cold_kill_c,
    pseudo_daily,
    snow_balance,
    snow_kill_c,
    wang_engel,
)

WINTER_WHEAT = {
    "method": "gaez_winter",
    "dormancy_below_c": 5.0,
    "dormancy_max_days": 200,
    "cold_kill_c": {"oceanic": -8.0, "continental": -11.0},
    "vernalization": {
        "tvn": -1.0,
        "tvopt": 5.0,
        "tvx": 15.0,
        "vd0": 10.0,
        "vd100": 45.0,
        "after_days": 60,
    },
    "cycles": [
        {"pre_days": 35, "post_days": 105, "heat_units": [1300, 1400, 2050, 2300]},
        {"pre_days": 40, "post_days": 120, "heat_units": [1400, 1500, 2200, 2500]},
        {"pre_days": 45, "post_days": 135, "heat_units": [1500, 1600, 2350, 2700]},
        {"pre_days": 50, "post_days": 150, "heat_units": [1600, 1700, 2500, 2900]},
    ],
}

# Monthly mean temperatures, January first.
_KANSAS = [-1, 2, 7, 13, 18, 24, 27, 26, 21, 14, 6, 0]
_TROPICS = [25] * 12
_SIBERIA = [-25, -22, -12, -2, 7, 14, 17, 14, 6, -4, -16, -23]


def _climate(tavg, y=40.0, prec=50.0, spread=5.0):
    tavg = np.asarray(tavg, dtype="float64")
    grid = lambda v: xr.DataArray(  # noqa: E731
        v.reshape(12, 1, 1),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [y], "x": [0.0]},
    )
    climate = MonthlyClimate(
        tmin=grid(tavg - spread),
        tmax=grid(tavg + spread),
        prec=grid(np.full(12, float(prec))),
    )
    # ET0 (the snow balance's sublimation) by Hargreaves, as the expected values were.
    return climate.with_et0(hargreaves_monthly(climate))


def _score(tavg, block=WINTER_WHEAT, **kwargs):
    return float(WinterSeason.from_profile(block).score(_climate(tavg, **kwargs)).squeeze())


# Any amount of post-winter warmth passes, so a test can isolate the other rules.
_ANY_HEAT = {
    **WINTER_WHEAT,
    "cycles": [{"pre_days": 40, "post_days": 120, "heat_units": [0, 1, 1e6, 1e7]}],
}


class TestPseudoDaily:
    def test_mid_month_days_carry_the_months_mean(self):
        daily = pseudo_daily(np.array(_KANSAS, dtype=float))
        assert daily.shape == (365,)
        assert daily[14] == pytest.approx(-1.0)  # 15 January
        assert daily[195] == pytest.approx(27.0)  # 15 July

    def test_the_year_wraps_from_december_into_january(self):
        daily = pseudo_daily(np.array(_KANSAS, dtype=float))
        # 31 December lies between mid-December (0) and mid-January (-1).
        assert -1.0 < daily[364] < 0.0

    def test_cells_are_interpolated_independently(self):
        both = pseudo_daily(np.array([_KANSAS, _TROPICS], dtype=float))
        assert both.shape == (2, 365)
        assert np.allclose(both[1], 25.0)


class TestWangEngel:
    def test_full_rate_at_the_optimum_and_none_outside_the_limits(self):
        t = np.array([-2.0, -1.0, 5.0, 15.0, 16.0])
        np.testing.assert_allclose(wang_engel(t, -1.0, 5.0, 15.0), [0, 0, 1, 0, 0], atol=1e-12)

    def test_the_rate_rises_and_falls_between(self):
        rate = wang_engel(np.array([2.0, 10.0]), -1.0, 5.0, 15.0)
        assert 0 < rate[0] < 1 and 0 < rate[1] < 1


class TestColdKill:
    @pytest.mark.parametrize(
        "seasonality, limit", [(15, -8.0), (20, -8.0), (27.5, -9.5), (35, -11.0), (45, -11.0)]
    )
    def test_the_limit_follows_continentality(self, seasonality, limit):
        # Fischer et al. 2002, Table 3.2: oceanic below 20 °C between warmest
        # and coldest month, continental above 35.
        assert cold_kill_c(np.array(seasonality, dtype=float), -8.0, -11.0) == pytest.approx(limit)


class TestWinterSeason:
    def test_a_kansas_winter_suits_winter_wheat(self):
        # VD^5 / (VD50^5 + VD^5) approaches 1 without reaching it.
        assert _score(_KANSAS) == pytest.approx(1.0, abs=0.01)

    def test_no_winter_below_5_means_no_dormancy_and_no_winter_wheat(self):
        assert _score(_TROPICS) == 0.0

    def test_a_siberian_winter_scores_zero(self):
        assert _score(_SIBERIA) == 0.0

    def test_a_dormancy_longer_than_the_maximum_scores_zero(self):
        # Kansas's winter below 5 °C lasts about 103 days.
        assert _score(_KANSAS, {**WINTER_WHEAT, "dormancy_max_days": 110}) > 0.99
        assert _score(_KANSAS, {**WINTER_WHEAT, "dormancy_max_days": 60}) == 0.0

    def test_a_thaw_does_not_end_the_winter(self):
        # GAEZ counts days below 5 °C (LGPt5 is "the number of days"); real winters
        # come in spells, so a February thaw to 8 °C does not end dormancy.
        assert _score([2, 8, 2, 10, 20, 25, 27, 26, 20, 14, 6, 1], _ANY_HEAT) > 0.99

    def test_the_200_day_limit_counts_cold_days_not_the_span(self):
        # A cold December and February around a 15 °C January: 43 days below
        # 5 °C in two spells, spread over about 93 days.
        split = [15, 1, 10, 15, 20, 25, 27, 26, 20, 15, 10, 1]
        no_cycle_rule = {**_ANY_HEAT, "cycles": [{"pre_days": 1, "post_days": 1,
                         "heat_units": [0, 1, 1e6, 1e7]}]}  # fmt: skip
        assert _score(split, {**no_cycle_rule, "dormancy_max_days": 43}) > 0.99
        assert _score(split, {**no_cycle_rule, "dormancy_max_days": 42}) == 0.0

    def test_winter_colder_than_the_cold_kill_limit_kills_the_crop(self):
        # Kansas's coldest day is -1 °C: survived at -8, killed at a limit of 0.
        assert (
            _score(_KANSAS, {**WINTER_WHEAT, "cold_kill_c": {"oceanic": 0.0, "continental": 0.0}})
            == 0.0
        )

    def test_a_continental_winter_is_survived_colder_than_an_oceanic_one(self):
        # Seasonality above 35 °C: the limit is -11, so -9.5 is survived and -12 is
        # not. No precipitation, so no snow.
        assert _score([-9.5, -5, 3, 13, 18, 24, 27, 26, 21, 14, 4, -4], prec=0) > 0.95
        assert _score([-12, -6, 3, 13, 18, 24, 27, 26, 21, 14, 4, -5], prec=0) == 0.0

    def test_too_little_cold_to_vernalize_scores_zero(self):
        # A winter that only just dips below 5 °C and warms past 15 within weeks
        # gives fewer than 10 vernalization days, even counting 60 days after.
        mild = [4.9, 29, 29, 29, 29, 29, 29, 29, 29, 29, 25, 12]
        no_hot_rule = {
            **_ANY_HEAT,
            "cycles": [{"pre_days": 40, "post_days": 1, "heat_units": [0, 1, 1e6, 1e7]}],
        }
        assert _score(mild, no_hot_rule) == 0.0
        # The same test passes a proper winter, so vernalization is what failed above.
        assert _score(_KANSAS, no_hot_rule) > 0.99

    def test_vernalization_continues_after_the_winter(self):
        # A winter mostly below -1 °C vernalizes little; the cool spring after it
        # (7 to 11 °C) supplies most of the vernalization days.
        steep = [-10, -10, 7, 9, 11, 18, 24, 26, 22, 14, -10, -10]
        assert _score(steep, _ANY_HEAT) > 0.95
        no_after = {
            **_ANY_HEAT,
            "vernalization": {**WINTER_WHEAT["vernalization"], "after_days": 0},
        }
        assert _score(steep, no_after) < 0.1

    def test_a_post_winter_day_above_30_c_scores_zero(self):
        # GAEZ v4 Table A4-3.2, winter wheat: no cycle days above 30 °C (L1 = 0).
        hot_spring = [-1, 2, 7, 13, 31, 31, 31, 31, 21, 14, 6, 0]
        assert _score(hot_spring, _ANY_HEAT) == 0.0
        assert _score(_KANSAS, _ANY_HEAT) > 0.99

    def test_partial_vernalization_scores_between(self):
        block = {**WINTER_WHEAT, "vernalization": {**WINTER_WHEAT["vernalization"], "vd100": 400.0}}
        assert 0.0 < _score(_KANSAS, block) < 1.0

    def test_heat_units_outside_every_cycles_range_score_zero(self):
        block = {
            **WINTER_WHEAT,
            "cycles": [{"pre_days": 40, "post_days": 120, "heat_units": [100, 150, 200, 250]}],
        }
        assert _score(_KANSAS, block) == 0.0

    def test_the_best_cycle_counts(self):
        good = {"pre_days": 40, "post_days": 120, "heat_units": [0, 1, 1e6, 1e7]}
        impossible = {"pre_days": 40, "post_days": 120, "heat_units": [1e6, 2e6, 3e6, 4e6]}
        for cycles in ([good, impossible], [impossible, good]):
            assert _score(_KANSAS, {**WINTER_WHEAT, "cycles": cycles}) > 0.99

    def test_the_year_must_hold_the_winter_and_the_whole_cycle(self):
        # Kansas: about 103 days of winter leave 262 for the cycle.
        fits = {"pre_days": 60, "post_days": 200, "heat_units": [0, 1, 1e6, 1e7]}
        too_long = {**fits, "pre_days": 100}
        assert _score(_KANSAS, {**WINTER_WHEAT, "cycles": [fits]}) > 0.99
        assert _score(_KANSAS, {**WINTER_WHEAT, "cycles": [too_long]}) == 0.0

    def test_heat_units_at_the_edge_of_the_range_score_three_quarters(self):
        # GAEZ: 1.0 in the optimum range, 0.75 at the edge of the suitable range.
        season = WinterSeason.from_profile(WINTER_WHEAT)
        assert season.heat_factor(np.array(1400.0), (1400, 1500, 2200, 2500)) == pytest.approx(0.75)
        assert season.heat_factor(np.array(1450.0), (1400, 1500, 2200, 2500)) == pytest.approx(
            0.875
        )
        assert season.heat_factor(np.array(1800.0), (1400, 1500, 2200, 2500)) == pytest.approx(1.0)
        assert season.heat_factor(np.array(2600.0), (1400, 1500, 2200, 2500)) == 0.0

    def test_snow_cover_lets_the_crop_survive_a_colder_winter(self):
        # The -12 °C winter above, with 80 mm a month falling as snow on days
        # below 0 °C: the snow lowers the limit (Fischer et al. 2002, Eq. 3.6).
        cold = [-12, -6, 3, 13, 18, 24, 27, 26, 21, 14, 4, -5]
        assert _score(cold, prec=0) == 0.0
        assert _score(cold, prec=80) > 0.95

    def test_the_snow_must_be_deep_enough(self):
        # About a month of snow lies by the coldest day (-12 °C). At 20 mm a
        # month that is 21 mm of water, 7.9 cm: the limit falls from -11 to
        # -11.87, not enough. At 30 mm, 11.9 cm: -12.31, enough.
        cold = [-12, -6, 3, 13, 18, 24, 27, 26, 21, 14, 4, -5]
        assert _score(cold, prec=20) == 0.0
        assert _score(cold, prec=30) > 0.95

    def test_snow_needs_days_whose_maximum_stays_below_0_c(self):
        # The same winter with days 15 °C warmer than the mean at their peak:
        # the precipitation falls as rain, and the crop is unprotected.
        cold = [-12, -6, 3, 13, 18, 24, 27, 26, 21, 14, 4, -5]
        assert _score(cold, prec=80, spread=15) == 0.0

    def test_missing_climate_stays_missing(self):
        climate = _climate(_KANSAS)
        climate = replace(climate, tmin=climate.tmin * np.nan)
        assert np.isnan(float(WinterSeason.from_profile(WINTER_WHEAT).score(climate).squeeze()))

    def test_the_method_must_be_named(self):
        with pytest.raises(ValueError, match="gaez_winter"):
            WinterSeason.from_profile({**WINTER_WHEAT, "method": "ecocrop"})

    def test_the_definition_and_caveat_say_what_is_and_is_not_modelled(self):
        calc = WinterSeason.from_profile(WINTER_WHEAT).calculator()
        assert "GAEZ v4" in calc.definition and "vernalization" in calc.definition
        assert "snow" in calc.definition and "Fischer" in calc.definition
        assert "monthly means" in calc.caveat and "cold snaps" in calc.caveat

    def test_the_thermal_climates_it_is_kept_out_of_are_named(self):
        # GAEZ v4 Table A4-6.1: winter wheat is grown in the subtropics and temperate zone.
        season = WinterSeason.from_profile({**WINTER_WHEAT, "not_in": ["boreal", "arctic"]})
        assert season.not_in == ("boreal", "arctic")
        assert "not in the boreal, not in the arctic" in season.calculator().definition
        assert WinterSeason.from_profile(WINTER_WHEAT).not_in == ()


class TestSnow:
    def test_snow_falls_below_0_c_and_melts_5_5_mm_per_degree(self):
        # GAEZ v4 Ch. 3: snow when the maximum is below 0 °C; melt 5.5 mm/°C.
        tx = np.array([[-5.0, -5.0, 2.0, 2.0]])
        ta = np.array([[-8.0, -8.0, -1.0, -1.0]])
        pr = np.array([[20.0, 10.0, 5.0, 0.0]])
        swe = snow_balance(ta, tx, pr, et0=np.zeros_like(pr))
        np.testing.assert_allclose(swe, [[20.0, 30.0, 19.0, 8.0]])

    def test_sublimation_takes_a_share_of_et0_when_above_freezing(self):
        # ks: 0 below 0 °C maximum; 0.1 with the mean below 0; 0.2 with it from 0 to 5.
        tx = np.array([[-5.0, 0.5, 0.5]])
        ta = np.array([[-8.0, -1.0, 1.0]])
        pr = np.array([[50.0, 0.0, 0.0]])
        et0 = np.array([[10.0, 10.0, 10.0]])
        swe = snow_balance(ta, tx, pr, et0)
        np.testing.assert_allclose(swe, [[50.0, 50 - 2.75 - 1.0, 50 - 2.75 - 1.0 - 2.75 - 2.0]])

    def test_snow_lowers_the_kill_limit_0_11_c_per_cm_down_to_minus_22(self):
        # Fischer et al. 2002 Eq. 3.6; depth from water at 0.26 g/cm3 (Sturm et
        # al. 2010, prairie snow): 26 mm of water is 10 cm of snow.
        assert snow_kill_c(np.array(-8.0), np.array(0.0)) == pytest.approx(-8.0)
        assert snow_kill_c(np.array(-8.0), np.array(26.0)) == pytest.approx(-9.1)
        assert snow_kill_c(np.array(-11.0), np.array(1000.0)) == pytest.approx(-22.0)
