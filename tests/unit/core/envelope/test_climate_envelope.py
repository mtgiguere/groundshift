from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
TIME_RANGE = TimeRange(start=datetime(2020, 1, 1), end=datetime(2021, 1, 1))

_PROFILE = {
    "crop_id": "coffee_arabica",
    "climate_envelope": {
        "thresholds": {
            "mean_annual_temp_c": {
                "viable_min": 15.0,
                "optimal_min": 18.0,
                "optimal_max": 24.0,
                "viable_max": 30.0,
            },
            "annual_precipitation_mm": {
                "viable_min": 1200.0,
                "optimal_min": 1500.0,
                "optimal_max": 2500.0,
                "viable_max": 3000.0,
            },
        }
    },
}


class _ConstantSource(ClimateDataSource):
    """Returns a uniform grid of a fixed value for each named variable."""

    def __init__(self, values: dict[str, float]) -> None:
        self._values = values

    def provenance(self) -> str:
        return "synthetic test climate"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        return xr.DataArray(np.full((4, 4), self._values[variable]))


def test_compute_envelope_returns_dataarray():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_compute_envelope_optimal_climate_scores_one():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0)


def test_compute_envelope_impossible_temp_scores_zero():
    source = _ConstantSource({"mean_annual_temp_c": 5.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.0)


def test_compute_envelope_applies_liebig_min():
    # Temp optimal, precip below viable → envelope = 0.0
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 100.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.0)


def test_compute_envelope_partial_score_reflects_worst_variable():
    # Temp on lower ramp (score=0.5), precip optimal (score=1.0) → min=0.5
    source = _ConstantSource({"mean_annual_temp_c": 16.5, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.5)


def test_compute_envelope_raises_on_unknown_source_variable():
    source = _ConstantSource({"mean_annual_temp_c": 21.0})  # missing precipitation
    with pytest.raises(KeyError):
        compute_envelope(_PROFILE, source, REGION, TIME_RANGE)


# --- growing_season: Ecocrop planting window scored with the thresholds


class _MonthlySource(_ConstantSource):
    """Constant named variables plus constant months for crop calculators."""

    def __init__(self, values, tavg, prec):
        super().__init__(values)
        self._tavg, self._prec = tavg, prec

    def compute(self, calculator, region, time_range):
        from groundshift.core.envelope.monthly import MonthlyClimate

        def grid(v):
            return xr.DataArray(np.full((12, 4, 4), float(v)), dims=("month", "y", "x"))

        return calculator.compute(
            MonthlyClimate(
                tmin=grid(self._tavg - 5), tmax=grid(self._tavg + 5), prec=grid(self._prec)
            )
        ).drop_vars(["month"], errors="ignore")

    def fetch(self, variable, region, time_range):
        return xr.DataArray(np.full((4, 4), self._values[variable]), dims=("y", "x"))


_SEASON = {
    "method": "ecocrop",
    "crop_cycle_days": {"min": 90, "max": 250},
    "mean_temp_c": {"viable_min": 5, "optimal_min": 15, "optimal_max": 23, "viable_max": 27},
    "season_rain_mm": {
        "viable_min": 300,
        "optimal_min": 750,
        "optimal_max": 900,
        "viable_max": 1600,
    },
}
_ALTITUDE = {"viable_min": 0.0, "optimal_min": 0.0, "optimal_max": 2000.0, "viable_max": 4000.0}


def _season_profile(thresholds):
    return {"climate_envelope": {"growing_season": _SEASON, "thresholds": thresholds}}


def test_a_growing_season_alone_is_scored():
    source = _MonthlySource({}, tavg=10.0, prec=150.0)
    result = compute_envelope(_season_profile({}), source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.5)


def test_a_growing_season_is_scored_with_the_other_thresholds_by_minimum():
    source = _MonthlySource({"altitude_m": 3000.0}, tavg=18.0, prec=150.0)
    profile = _season_profile({"altitude_m": _ALTITUDE})
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)
    source = _MonthlySource({"altitude_m": 1000.0}, tavg=10.0, prec=150.0)
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)


# --- winter_season: the better of the growing season and the winter season


class _SeasonalSource(_MonthlySource):
    """Months that follow a given annual cycle, so a winter can exist."""

    def __init__(self, values, tavg_by_month, prec):
        super().__init__(values, tavg=0.0, prec=prec)
        self._cycle = np.asarray(tavg_by_month, dtype=float)

    def compute(self, calculator, region, time_range):
        from groundshift.core.envelope.monthly import MonthlyClimate

        def grid(v):
            return xr.DataArray(
                np.broadcast_to(np.asarray(v, float).reshape(-1, 1, 1), (12, 4, 4)).copy(),
                dims=("month", "y", "x"),
            )

        climate = MonthlyClimate(
            tmin=grid(self._cycle - 5),
            tmax=grid(self._cycle + 5),
            prec=grid(np.full(12, self._prec)),
        )
        return calculator.compute(climate).drop_vars(["month"], errors="ignore")


_KANSAS = [-1, 2, 7, 13, 18, 24, 27, 26, 21, 14, 6, 0]
_WINTER = {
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
    "cycles": [{"pre_days": 40, "post_days": 120, "heat_units": [1400, 1500, 2200, 2500]}],
}


def test_a_winter_season_alone_is_scored():
    profile = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, 50.0), REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0, abs=0.01)


def test_with_both_seasons_the_better_one_counts():
    # GAEZ v4's wheat is "the better of" spring and winter wheat.
    dry_spring = {**_SEASON}  # monthly rain of 0 mm fails the Ecocrop season
    profile = {
        "climate_envelope": {
            "growing_season": dry_spring,
            "winter_season": _WINTER,
            "thresholds": {},
        }
    }
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, 0.0), REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0, abs=0.01)
    tropics = _SeasonalSource({}, [20] * 12, 150.0)  # no winter: the Ecocrop season decides
    alone = compute_envelope(_season_profile({}), tropics, REGION, TIME_RANGE)
    both = compute_envelope(profile, tropics, REGION, TIME_RANGE)
    np.testing.assert_allclose(both.values, alone.values)


def test_the_better_season_is_still_held_to_the_thresholds():
    source = _SeasonalSource({"altitude_m": 3000.0}, _KANSAS, 50.0)
    profile = {
        "climate_envelope": {"winter_season": _WINTER, "thresholds": {"altitude_m": _ALTITUDE}}
    }
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)


# --- subtropical_season: GAEZ v4's sub-tropical wheat, kept out of the tropical lowland

_SUBTROPICAL = {
    "method": "gaez_profile",
    "name": "sub-tropical wheat",
    "trend": "downward",
    "lgpt5_min_days": 365,
    "not_in": ["tropical lowland"],
    "cycles": [
        {"days": 105, "heat_units": [1400, 1500, 2050, 2300]},
        {"days": 150, "heat_units": [1700, 1800, 2500, 2900]},
    ],
    "constraints": [{"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]}],
}
_SANLIURFA = [5.4, 7, 11, 16, 22, 28, 32, 31, 26, 19, 12, 7]


def _subtropical_profile(season=_SUBTROPICAL, **seasons):
    return {"climate_envelope": {"subtropical_season": season, **seasons, "thresholds": {}}}


def test_a_subtropical_season_scores_a_mild_winter_that_the_others_miss():
    # GAEZ v4's wheat is the better of spring (with sub-tropical) and winter wheat.
    source = _SeasonalSource({"altitude_m": 400.0}, _SANLIURFA, 0.0)
    winter_only = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    assert float(compute_envelope(winter_only, source, REGION, TIME_RANGE).mean()) == 0.0
    both = _subtropical_profile(winter_season=_WINTER)
    assert float(compute_envelope(both, source, REGION, TIME_RANGE).mean()) > 0.99


_SEASONAL_LOWLAND = [18.5, 19, 21, 23, 25, 26, 26, 25, 24, 22, 20, 19]  # coldest 18.5, mean 22.4


@pytest.mark.parametrize(
    "tavg, altitude, lowland",
    [
        # Every month above 18 °C at sea level, annual mean above 20: tropical lowland.
        (20.5, 0.0, True),
        (_SEASONAL_LOWLAND, 0.0, True),
        # 15 °C at 600 m is 18.3 °C at sea level: tropical, but a highland (mean 15).
        (15.0, 600.0, False),
        # At 500 m, 17.75 °C: not tropical at all.
        (15.0, 500.0, False),
    ],
)
def test_the_subtropical_season_is_not_scored_in_the_tropical_lowland(tavg, altitude, lowland):
    # GAEZ v4 Table A4-6.1: sub-tropical wheat is allowed in the tropical highland,
    # not the lowland (Table 3-1).
    monthly = tavg if isinstance(tavg, list) else [tavg] * 12
    source = _SeasonalSource({"altitude_m": altitude}, monthly, 0.0)
    unmasked = compute_envelope(
        _subtropical_profile({**_SUBTROPICAL, "not_in": []}), source, REGION, TIME_RANGE
    )
    masked = compute_envelope(_subtropical_profile(), source, REGION, TIME_RANGE)
    assert float(unmasked.mean()) > 0.5
    assert float(masked.mean()) == (0.0 if lowland else float(unmasked.mean()))


def test_without_altitude_the_climate_cannot_be_told_and_the_run_stops():
    source = _SeasonalSource({}, _SANLIURFA, 0.0)
    with pytest.raises(KeyError):
        compute_envelope(_subtropical_profile(), source, REGION, TIME_RANGE)


def test_altitude_is_named_among_the_scored_variables_when_the_climate_needs_it():
    from groundshift.core.envelope.climate_envelope import scored_variables

    assert scored_variables(_subtropical_profile()) == ["altitude_m"]
    assert scored_variables(_subtropical_profile({**_SUBTROPICAL, "not_in": []})) == []


# --- water_balance: each season judged on GAEZ v4's crop water balance

_WATER_BALANCE = {
    "method": "gaez",
    "soil_water_mm": 100.0,
    "depletion_fraction": 0.55,
    "crop_types": {
        "winter wheat": {
            "stages_pct": [15, 30, 0, 12, 23, 20],
            "kc": [0.40, 1.15, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.60, 0.50, 0.20],
            "ky_total": 1.05,
        },
        "spring wheat": {
            "stages_pct": [15, 25, 0, 13, 27, 20],
            "kc": [0.30, 1.10, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.65, 0.55, 0.20],
            "ky_total": 1.15,
        },
    },
}


def _watered(**seasons):
    return {"climate_envelope": {"water_balance": _WATER_BALANCE, **seasons, "thresholds": {}}}


def test_each_season_carries_the_water_type_it_names():
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = _watered(
        growing_season={**_SEASON, "water": "spring wheat"},
        winter_season={**_WINTER, "water": "winter wheat"},
        subtropical_season={**_SUBTROPICAL, "water": "spring wheat"},
    )
    named = [(label, season.water.name) for label, season in profile_seasons(profile)]
    assert named == [
        ("growing season", "spring wheat"),
        ("winter season", "winter wheat"),
        ("sub-tropical wheat", "spring wheat"),
    ]


def test_without_a_water_balance_the_seasons_judge_temperature_only():
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    assert [season.water for _, season in profile_seasons(profile)] == [None]


@pytest.mark.parametrize(("prec", "low", "high"), [(0.0, 0.0, 0.0), (300.0, 0.99, 1.0)])
def test_a_watered_winter_season_needs_the_rain(prec, low, high):
    profile = _watered(winter_season={**_WINTER, "water": "winter wheat"})
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, prec), REGION, TIME_RANGE)
    assert low <= float(result.mean()) <= high


def test_a_watered_subtropical_season_is_still_kept_out_of_the_tropical_lowland():
    profile = _watered(subtropical_season={**_SUBTROPICAL, "water": "spring wheat"})
    source = _SeasonalSource({"altitude_m": 0.0}, _SEASONAL_LOWLAND, 300.0)
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == 0.0


_RAIN = {"viable_min": 300.0, "optimal_min": 750.0, "optimal_max": 900.0, "viable_max": 1600.0}


@pytest.mark.parametrize("where", ["thresholds", "season"])
def test_a_shortfall_judged_twice_is_refused(where):
    # A water balance and a rainfall lower limit both judge too little rain; a run
    # picks one with for_water_regime (core/envelope/water.py).
    profile = _watered(growing_season={**_SEASON, "water": "spring wheat"})
    if where == "thresholds":
        del profile["climate_envelope"]["growing_season"]["season_rain_mm"]
        profile["climate_envelope"]["thresholds"] = {"annual_precipitation_mm": _RAIN}
    source = _MonthlySource({"annual_precipitation_mm": 800.0}, tavg=18.0, prec=150.0)
    with pytest.raises(ValueError, match="for_water_regime"):
        compute_envelope(profile, source, REGION, TIME_RANGE)


def test_a_balance_with_only_the_upper_rainfall_limits_is_scored():
    from groundshift.core.envelope.water import for_water_regime

    profile = _watered(growing_season={**_SEASON, "water": "spring wheat"})
    profile["climate_envelope"]["thresholds"] = {"annual_precipitation_mm": _RAIN}
    scored = for_water_regime(profile, "rainfed")
    wet = _MonthlySource({"annual_precipitation_mm": 3000.0}, tavg=18.0, prec=250.0)
    assert float(compute_envelope(scored, wet, REGION, TIME_RANGE).mean()) == 0.0
