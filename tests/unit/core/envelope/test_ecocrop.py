"""Ecocrop's planting-window method, as implemented in Recocrop (Hijmans 2020).

Monthly values are interpolated to 24 half-months; each half-month is scored
on the crop's limits; the season score is the worst half-month of the season;
the result is the best planting date. Expected values below follow Recocrop's
source (R/params.R, src/ecocrop.cpp) by hand.
"""

import math

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.ecocrop import (
    EcocropSeason,
    best_planting_window,
    half_months,
)
from groundshift.core.envelope.monthly import MonthlyClimate

WHEAT = {
    "method": "ecocrop",
    "crop_cycle_days": {"min": 90, "max": 250},
    "mean_temp_c": {"viable_min": 5, "optimal_min": 15, "optimal_max": 23, "viable_max": 27},
    "season_rain_mm": {
        "viable_min": 300,
        "optimal_min": 750,
        "optimal_max": 900,
        "viable_max": 1600,
    },
    "killing_temp_c": -20,
}


def _climate(tavg, prec, tmin=None):
    def grid(values):
        return xr.DataArray(
            np.array(values, dtype="float64").reshape(12, 1, 1),
            dims=("month", "y", "x"),
            coords={"month": np.arange(1, 13), "y": [10.0], "x": [0.0]},
        )

    tavg = np.broadcast_to(np.asarray(tavg, dtype="float64"), 12)
    tmin = tavg - 5 if tmin is None else np.broadcast_to(np.asarray(tmin, dtype="float64"), 12)
    tmax = 2 * tavg - tmin
    return MonthlyClimate(tmin=grid(tmin), tmax=grid(tmax), prec=grid(np.broadcast_to(prec, 12)))


def _score(season, climate):
    return float(season.score(climate).squeeze())


def test_season_length_is_the_shortest_cycle_plus_up_to_30_days_rounded_to_15():
    # Recocrop: GMIN + min(30, GMAX - GMIN), then 15 * round(d / 15).
    assert EcocropSeason.from_profile(WHEAT).duration_days == 120
    short = {**WHEAT, "crop_cycle_days": {"min": 65, "max": 65}}
    assert EcocropSeason.from_profile(short).duration_days == 60


def test_season_rainfall_becomes_monthly_limits_as_recocrop_divides_it():
    # Mean cycle 170 days; divisors (200, 185, 155, 140) / 30, rounded.
    assert EcocropSeason.from_profile(WHEAT).monthly_rain_mm == (45, 122, 174, 343)


def test_an_open_rainfall_bound_stays_open_and_scores_as_no_limit():
    # A crop water balance judges too little rain; the upper limits still judge too much.
    rain = {**WHEAT["season_rain_mm"], "viable_min": -math.inf, "optimal_min": -math.inf}
    season = EcocropSeason.from_profile({**WHEAT, "season_rain_mm": rain})
    assert season.monthly_rain_mm == (-math.inf, -math.inf, 174, 343)
    assert "monthly rainfall at most 174/343 mm" in season.calculator().definition


def test_half_months_put_the_1st_between_two_months_and_the_15th_on_the_month():
    steps = half_months(np.arange(1.0, 13.0).reshape(12, 1, 1))
    assert steps.shape == (24, 1, 1)
    assert steps[:4, 0, 0].tolist() == [6.5, 1.0, 1.5, 2.0]  # Jan 1 = mean(Dec, Jan)


def test_the_best_window_is_the_best_of_each_windows_worst_step_wrapping_the_year():
    scores = np.zeros((24, 1, 1))
    scores[22:] = 1.0
    scores[:2] = 1.0  # good from mid-December to mid-January only
    assert best_planting_window(scores, 4)[0, 0] == 1.0
    assert best_planting_window(scores, 5)[0, 0] == 0.0


def test_a_climate_inside_every_limit_all_year_scores_1():
    assert _score(EcocropSeason.from_profile(WHEAT), _climate(18, 150)) == 1.0


def test_one_good_season_is_enough():
    # Six mild, wet months (December to May); the rest too hot and dry for wheat.
    tavg = [18, 18, 18, 18, 18, 35, 35, 35, 35, 35, 35, 18]
    prec = [150, 150, 150, 150, 150, 0, 0, 0, 0, 0, 0, 150]
    assert _score(EcocropSeason.from_profile(WHEAT), _climate(tavg, prec)) == 1.0


def test_a_good_season_shorter_than_the_crop_cycle_is_not_enough():
    tavg = [18, 18, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35]
    assert _score(EcocropSeason.from_profile(WHEAT), _climate(tavg, 150)) == 0.0


def test_partial_suitability_follows_the_trapezoid():
    # 10 °C all year: (10 - 5) / (15 - 5) = 0.5.
    assert _score(EcocropSeason.from_profile(WHEAT), _climate(10, 150)) == pytest.approx(0.5)


def test_too_little_rain_in_every_month_scores_0():
    assert _score(EcocropSeason.from_profile(WHEAT), _climate(18, 30)) == 0.0


def test_killing_cold_ends_only_the_seasons_that_include_it():
    tmin = [-25] + [10] * 11
    season = EcocropSeason.from_profile(WHEAT)
    assert _score(season, _climate(18, 150, tmin=tmin)) == 1.0
    assert _score(season, _climate(18, 150, tmin=-25)) == 0.0


def test_without_a_killing_temperature_cold_nights_are_not_scored():
    no_ktmp = {k: v for k, v in WHEAT.items() if k != "killing_temp_c"}
    assert _score(EcocropSeason.from_profile(no_ktmp), _climate(18, 150, tmin=-25)) == 1.0


def test_a_missing_month_makes_the_cell_missing():
    prec = [150.0] * 12
    prec[5] = np.nan
    assert np.isnan(_score(EcocropSeason.from_profile(WHEAT), _climate(18, prec)))


def test_the_calculator_names_the_method_and_its_settings():
    calculator = EcocropSeason.from_profile(WHEAT).calculator()
    assert "Ecocrop" in calculator.definition and "Recocrop" in calculator.definition
    assert "120-day" in calculator.definition
    assert "monthly mean minimum" in calculator.caveat


def test_season_rainfall_is_optional():
    # Recocrop scores whichever predictors it is given; a profile may score
    # rainfall another way (e.g. as annual rainfall, as Ecocrop labels it).
    no_rain = {k: v for k, v in WHEAT.items() if k != "season_rain_mm"}
    season = EcocropSeason.from_profile(no_rain)
    assert season.monthly_rain_mm is None
    assert _score(season, _climate(18, 0)) == 1.0
    assert "rainfall" not in season.calculator().definition
