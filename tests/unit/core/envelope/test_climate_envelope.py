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
