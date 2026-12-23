"""GAEZ v4 perennials scored over the year (core/envelope/perennial.py).

FAO & IIASA (2021), GAEZ v4 Model Documentation, doi:10.4060/cb4744en: cocoa's
temperature profile and humidity limits (Table A4-3.10, "Cococa"), its cycle and
heat units (Table A4-6.1), and the adjustment of a perennial's harvest index
for a short growing period (Ch. 4, Table 4-1).
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.crop_water import SoilWater
from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.humidity import RH_ANNUAL, RH_LOWEST_MONTH
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.perennial import GrowingPeriodWater, PerennialSeason

_COLD = [f"L{k}{t}" for k in range(5, 10) for t in "ab"]
COCOA = {
    "method": "gaez_perennial",
    "name": "cocoa (comun)",
    "cycle_days": 300,
    "heat_units": [7750, 8500, 9750, 10950],
    "not_in": ["tropical highland", "temperate", "boreal", "arctic"],
    "constraints": [
        {"days_in": _COLD, "at_most": [0, 0, 0]},
        {"days_in": ["L4a", "L4b"], "at_most": [0, 0.167, 0.167]},
        {"days_in": ["L1a", "L1b"], "at_most": [0.167, 0.5, 0.667]},
    ],
    "humidity": [
        {"variable": RH_ANNUAL, "at_least": [0.70, 0.60, 0.60]},
        {"variable": RH_ANNUAL, "at_most": [0.85, 0.90, 0.90]},
        {"variable": RH_LOWEST_MONTH, "at_least": [0.50, 0.45, 0.40]},
        {"variable": RH_LOWEST_MONTH, "at_most": [0.80, 0.85, 0.85]},
    ],
}
WET = [200.0] * 12


def _grid(values):
    return xr.DataArray(
        np.asarray(values, dtype="float64").reshape(12, 1, 1),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [5.0], "x": [0.0]},
    )


def _climate(tavg, prec=WET, diurnal=8.0):
    tavg = np.broadcast_to(np.asarray(tavg, dtype="float64"), (12,))
    climate = MonthlyClimate(
        tmin=_grid(tavg - diurnal / 2), tmax=_grid(tavg + diurnal / 2), prec=_grid(prec)
    )
    # ET0 by Hargreaves, as the expected values were worked out on it.
    return climate.with_et0(hargreaves_monthly(climate))


def _held(rhavg=0.78, rhmin=0.68):
    cell = lambda v: xr.DataArray([[v]], dims=("y", "x"), coords={"y": [5.0], "x": [0.0]})  # noqa: E731
    return {RH_ANNUAL: cell(rhavg), RH_LOWEST_MONTH: cell(rhmin)}


def _score(tavg, block=COCOA, held=None, prec=WET, **season):
    s = PerennialSeason.from_profile(block, **season)
    return float(s.score(_climate(tavg, prec), _held() if held is None else held).squeeze())


class TestTemperature:
    def test_a_warm_humid_lowland_year_suits_cocoa(self):
        assert _score(25.0) == pytest.approx(1.0)

    def test_heat_units_are_counted_over_the_year(self):
        # 25 °C for 365 days is 9125, in the optimum range 8500-9750; over the
        # 300-day cycle it would be 7500, short of the range (ours: see module).
        assert _score(25.0) == pytest.approx(1.0)

    def test_a_cooler_year_short_of_the_optimum_heat_scores_less(self):
        # 22 °C: 8030 heat units, 0.75 at 7750 rising to 1 at 8500.
        assert _score(22.0) == pytest.approx(0.75 + 0.25 * (8030 - 7750) / 750)

    def test_a_day_at_or_below_15_c_rules_cocoa_out(self):
        # N5-N9 at most 0: no day at 15 °C or below.
        cool_season = [24, 24, 24, 22, 20, 17, 13, 14, 18, 22, 24, 24]
        assert _score(cool_season) == 0.0

    def test_days_in_15_to_20_c_cost_up_to_a_sixth_of_the_year(self):
        # N4 at most 0 / 0.167 / 0.167 of the year: some cool days score between
        # 0.75 and 1, more than 61 days rule it out.
        # On the seasonal curve: 21 days in 15-20 °C, and 92 (heat units still
        # within their range, 7965).
        mild = [24, 24, 24, 23, 22, 21, 19.5, 21, 22, 23, 24, 24]
        cooler = [24, 24, 23, 22, 21, 19, 18, 19, 21, 23, 24, 24]
        assert 0.75 <= _score(mild) < 1.0
        assert _score(cooler) == 0.0

    def test_days_above_30_c_cost_yield_and_most_of_the_year_rules_it_out(self):
        # N1 at most 0.167 / 0.5 / 0.667 of the year, every day counted, rising or falling.
        assert _score(31.0) == 0.0
        hot_season = [27, 29, 31, 32, 32, 31, 29, 27, 27, 27, 27, 27]
        assert 0.75 < _score(hot_season) < 1.0


class TestHumidity:
    @pytest.mark.parametrize(
        "rhavg, rhmin, expected",
        [
            (0.65, 0.68, 0.875),  # RHavg between 0.6 and the optimum 0.7
            (0.55, 0.50, 0.0),  # RHavg below 0.6: not suitable
            (0.875, 0.70, 0.875),  # RHavg above the optimum 0.85
            (0.78, 0.42, 0.3),  # RHmin between 0.40 and 0.45: 0.75 x 0.4
            (0.78, 0.475, 0.875),  # RHmin between 0.45 and the optimum 0.5
        ],
    )
    def test_gaezs_humidity_limits_score_by_type_a(self, rhavg, rhmin, expected):
        assert _score(25.0, held=_held(rhavg, rhmin)) == pytest.approx(expected)

    def test_the_most_limiting_constraint_sets_the_score(self):
        # fc1 = min over the temperature and humidity constraints (Ch. 4).
        assert _score(22.0, held=_held(0.65, 0.68)) == pytest.approx(0.75 + 0.25 * 280 / 750)
        assert _score(22.0, held=_held(0.62, 0.68)) == pytest.approx(0.75 + 0.25 * 0.2)

    def test_a_cell_without_humidity_is_not_scored(self):
        assert np.isnan(_score(25.0, held=_held(np.nan, 0.6)))

    def test_humidity_limits_without_humidity_are_refused_by_name(self):
        season = PerennialSeason.from_profile(COCOA)
        with pytest.raises(ValueError, match="relative_humidity_lowest_month_fraction"):
            season.score(_climate(25.0), {RH_ANNUAL: _held()[RH_ANNUAL]})

    def test_humidity_on_another_grid_is_refused(self):
        moved = {k: v.assign_coords(x=[1.0]) for k, v in _held().items()}
        with pytest.raises(ValueError, match="same grid"):
            PerennialSeason.from_profile(COCOA).score(_climate(25.0), moved)

    def test_held_variables_are_the_humidity_the_limits_name(self):
        assert PerennialSeason.from_profile(COCOA).held_variables == (RH_ANNUAL, RH_LOWEST_MONTH)


class TestGrowingPeriod:
    def test_gaezs_sugarcane_example(self):
        # Ch. 4: rain-fed sugarcane, CYCmax 330 days, 240 growing period days,
        # alpha 120, beta 180: fpHI = (240 - 120) / 180 = 0.667.
        water = GrowingPeriodWater(120.0, 180.0, SoilWater(100.0, 0.5))
        assert water.factor(np.array([240.0]), 330)[0] == pytest.approx(0.667, abs=1e-3)

    def test_cocoa_loses_yield_below_270_days_and_all_of_it_at_90(self):
        # Table 4-1, cocoa: alpha 90, beta 180. The adjustment applies below the
        # critical length (alpha + beta): at most 1.
        water = GrowingPeriodWater(90.0, 180.0, SoilWater(100.0, 0.5))
        lgp = np.array([365.0, 300.0, 270.0, 240.0, 180.0, 90.0, 60.0])
        np.testing.assert_allclose(water.factor(lgp, 300), [1, 1, 1, 150 / 180, 0.5, 0, 0])

    def test_the_effective_cycle_is_the_growing_period_or_the_cycle_whichever_is_shorter(self):
        water = GrowingPeriodWater(90.0, 180.0, SoilWater(100.0, 0.5))
        assert water.factor(np.array([365.0]), 240)[0] == pytest.approx(150 / 180)

    def _season(self):
        block = {**COCOA, "water": {"harvest_index": [90, 180]}}
        return dict(block=block, soil=SoilWater(100.0, 0.5))

    def test_rain_all_year_costs_nothing(self):
        assert _score(25.0, **self._season()) == pytest.approx(1.0)

    def test_a_long_dry_season_costs_yield(self):
        dry = [0, 0, 0, 0, 250, 250, 250, 250, 250, 250, 250, 0]
        assert 0.0 < _score(25.0, prec=dry, **self._season()) < 1.0

    def test_a_year_without_rain_has_no_growing_period_and_scores_0(self):
        assert _score(25.0, prec=[0.0] * 12, **self._season()) == 0.0

    def test_a_cell_without_rainfall_is_not_scored(self):
        prec = [200.0] * 11 + [np.nan]
        assert np.isnan(_score(25.0, prec=prec, **self._season()))

    def test_it_says_how_the_growing_period_is_counted_and_what_may_not_hold(self):
        water = GrowingPeriodWater(90.0, 180.0, SoilWater(100.0, 0.5))
        assert "reference water balance" in water.describe()
        assert "Table 4-1" in water.describe()
        assert "100 mm" in water.describe()
        assert "spread evenly" in water.caveat()
        # ET0's method and weakness are the run's, said once (caveats.py).
        assert "Hargreaves" not in water.describe() + water.caveat()

    def test_water_needs_the_soil_of_gaezs_reference_balance(self):
        with pytest.raises(ValueError, match="water_balance"):
            PerennialSeason.from_profile({**COCOA, "water": {"harvest_index": [90, 180]}})


class TestProfile:
    def test_the_method_is_named(self):
        with pytest.raises(ValueError, match="gaez_perennial"):
            PerennialSeason.from_profile({**COCOA, "method": "gaez_profile"})

    def test_its_cycle_names_the_gaez_table_rows(self):
        assert PerennialSeason.from_profile(COCOA).cycle_names == ("300",)

    def test_the_definition_cites_gaez_and_says_heat_is_counted_over_the_year(self):
        calc = PerennialSeason.from_profile(COCOA).calculator(_held())
        assert "A4-3.10" in calc.definition
        assert "over the year" in calc.definition
        assert "relative humidity" in calc.definition
        assert "monthly means" in calc.caveat

    def test_the_caveat_says_humidity_does_not_change_with_the_period(self):
        # Neither WorldClim's historical weather nor its projections carry humidity:
        # every period reads the same (core/envelope/humidity.py).
        caveat = PerennialSeason.from_profile(COCOA).calculator(_held()).caveat
        assert "relative humidity is the same for every period" in caveat

    def test_the_calculator_scores_the_season_with_its_humidity(self):
        calc = PerennialSeason.from_profile(COCOA).calculator(_held(0.65, 0.68))
        assert float(calc.compute(_climate(25.0)).squeeze()) == pytest.approx(0.875)
