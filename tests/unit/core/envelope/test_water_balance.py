"""Dry months, from monthly rainfall and the climate's reference evapotranspiration.

A month is dry when rainfall is below half of ET0: the threshold FAO's
agro-ecological zoning uses for the growing period (FAO Soils Bulletin 73,
1996: rains become effective "once P is equal to, or exceeds, half ET").
ET0 itself is tested in test_et0.py.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.water_balance import dry_months


def _cell(values, latitude: float) -> xr.DataArray:
    return xr.DataArray(
        np.array(values, dtype="float64").reshape(12, 1, 1),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [latitude], "x": [38.0]},
    )


_TMIN = [10, 11, 12, 12, 12, 11, 10, 10, 10, 10, 10, 9]
_TMAX = [24, 25, 26, 25, 25, 23, 20, 20, 22, 23, 23, 23]


def _climate(prec, latitude: float = 9.0) -> MonthlyClimate:
    climate = MonthlyClimate(
        tmin=_cell(_TMIN, latitude), tmax=_cell(_TMAX, latitude), prec=_cell(prec, latitude)
    )
    return climate.with_et0(hargreaves_monthly(climate))


def _half_et0() -> np.ndarray:
    return 0.5 * _climate([0] * 12).et0.squeeze().values


def test_a_month_is_dry_when_rain_is_below_half_et0():
    half = _half_et0()
    # Three months just under the threshold, the rest well above.
    prec = half * 3
    prec[[0, 1, 11]] = half[[0, 1, 11]] - 0.1
    assert float(dry_months(_climate(prec)).squeeze()) == 3


def test_rain_equal_to_half_et0_is_not_dry():
    # FAO 1996: rains are effective "once P is equal to, or exceeds, half ET".
    assert float(dry_months(_climate(_half_et0())).squeeze()) == 0


def test_the_fraction_of_et0_is_a_parameter():
    half = _half_et0()
    # Rain at 60% of ET0 every month: not dry at 0.5, dry at 0.7.
    prec = half * 1.2
    assert float(dry_months(_climate(prec), fraction=0.5).squeeze()) == 0
    assert float(dry_months(_climate(prec), fraction=0.7).squeeze()) == 12


def test_a_missing_month_makes_the_cell_missing_not_fewer_dry_months():
    prec = np.zeros(12)
    prec[4] = np.nan
    assert np.isnan(float(dry_months(_climate(prec)).squeeze()))


def test_a_month_without_et0_makes_the_cell_missing():
    climate = _climate([50.0] * 12)
    gap = climate.with_et0(climate.et0.where(climate.et0["month"] != 5))
    assert np.isnan(float(dry_months(gap).squeeze()))


def test_dry_months_are_counted_on_the_climates_own_et0():
    # Rain of 50 mm a month is dry against 120 mm of ET0, not 80.
    climate = _climate([50.0] * 12)
    month = climate.tmin["month"]
    et0 = xr.DataArray([120.0] * 6 + [80.0] * 6, dims="month", coords={"month": month})
    assert float(dry_months(climate.with_et0(et0)).squeeze()) == 6


def test_another_et0_can_be_given_and_replaces_the_climates():
    # The Hargreaves check counts dry months on both methods with the same rule.
    climate = _climate([50.0] * 12)
    month = climate.tmin["month"]
    et0 = xr.DataArray([120.0] * 6 + [80.0] * 6, dims="month", coords={"month": month})
    assert float(dry_months(climate, et0=et0).squeeze()) == 6


def test_a_climate_without_et0_is_refused():
    climate = MonthlyClimate(
        tmin=_cell(_TMIN, 9.0), tmax=_cell(_TMAX, 9.0), prec=_cell([0] * 12, 9.0)
    )
    with pytest.raises(ValueError, match="ET0"):
        dry_months(climate)
