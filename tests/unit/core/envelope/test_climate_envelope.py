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
