"""Reference evapotranspiration and dry months, from monthly temperature and rainfall.

ET0 uses FAO-56's temperature-only Hargreaves equation (Allen et al. 1998,
Eq. 52) because projections carry only tmin, tmax and rainfall, and one method
for baseline and projections keeps them comparable. Extraterrestrial radiation
is FAO-56 Eqs. 21-25, on the 15th of each month as FAO-56's Annex 2 tables.
The expected radiation values are FAO-56's own worked examples.

A month is dry when rainfall is below half of ET0: the threshold FAO's
agro-ecological zoning uses for the growing period (FAO Soils Bulletin 73,
1996: rains become effective "once P is equal to, or exceeds, half ET").
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.water_balance import (
    MID_MONTH_DAY,
    dry_months,
    extraterrestrial_radiation,
    hargreaves_et0,
    monthly_et0,
)


@pytest.mark.parametrize(
    ("example", "latitude", "day", "expected"),
    [
        ("Example 8, 20°S, 3 September", -20.0, 246, 32.2),
        ("Example 10, Rio de Janeiro, 15 May", -(22 + 54 / 60), 135, 25.1),
        ("Example 15, Lyon, 15 July", 45 + 43 / 60, 196, 40.6),
        ("Example 16, Bangkok, 15 April", 13 + 44 / 60, 105, 38.1),
    ],
)
def test_extraterrestrial_radiation_matches_fao56_worked_examples(example, latitude, day, expected):
    # MJ m-2 day-1; FAO-56 rounds to 0.1.
    assert extraterrestrial_radiation(latitude, day) == pytest.approx(expected, abs=0.05)


def test_mid_month_days_are_the_15th_of_each_month():
    # FAO-56 uses J = 105 for 15 April, 135 for 15 May, 196 for 15 July.
    assert MID_MONTH_DAY[3] == 105
    assert MID_MONTH_DAY[4] == 135
    assert MID_MONTH_DAY[6] == 196
    assert len(MID_MONTH_DAY) == 12


def test_no_radiation_in_polar_night_and_full_day_in_polar_summer():
    # Beyond the polar circles the sunset-angle formula leaves its domain;
    # the sun either never rises (Ra = 0) or never sets.
    assert extraterrestrial_radiation(80.0, MID_MONTH_DAY[11]) == 0.0
    summer = extraterrestrial_radiation(80.0, MID_MONTH_DAY[5])
    assert np.isfinite(summer)
    assert summer > extraterrestrial_radiation(45.0, MID_MONTH_DAY[5])


def test_hargreaves_equation():
    # FAO-56 Eq. 52: ET0 = 0.0023 (Tmean + 17.8) (Tmax - Tmin)^0.5 Ra, Ra in mm/day.
    expected = 0.0023 * (22.5 + 17.8) * 15**0.5 * 15.0
    assert hargreaves_et0(15.0, 30.0, 15.0) == pytest.approx(expected)


def test_hargreaves_never_negative_in_extreme_cold():
    # Below -17.8 °C mean the equation turns negative; there is no evaporative
    # demand to speak of, so it is zero.
    assert hargreaves_et0(-40.0, -30.0, 5.0) == 0.0


def _cell(values, latitude: float) -> xr.DataArray:
    return xr.DataArray(
        np.array(values, dtype="float64").reshape(12, 1, 1),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [latitude], "x": [38.0]},
    )


_TMIN = [10, 11, 12, 12, 12, 11, 10, 10, 10, 10, 10, 9]
_TMAX = [24, 25, 26, 25, 25, 23, 20, 20, 22, 23, 23, 23]
_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _climate(prec, latitude: float = 9.0) -> MonthlyClimate:
    return MonthlyClimate(
        tmin=_cell(_TMIN, latitude), tmax=_cell(_TMAX, latitude), prec=_cell(prec, latitude)
    )


def test_monthly_et0_is_the_daily_rate_on_the_15th_times_the_days_in_the_month():
    climate = _climate([0] * 12, latitude=9.0)
    et0 = monthly_et0(climate).squeeze().values
    for i in range(12):
        ra_mm = 0.408 * extraterrestrial_radiation(9.0, MID_MONTH_DAY[i])
        daily = hargreaves_et0(_TMIN[i], _TMAX[i], ra_mm)
        assert et0[i] == pytest.approx(daily * _DAYS[i])


def test_monthly_et0_uses_each_cells_own_latitude():
    north = monthly_et0(_climate([0] * 12, latitude=9.0)).squeeze().values
    south = monthly_et0(_climate([0] * 12, latitude=-9.0)).squeeze().values
    # Same temperatures, opposite seasons of sunshine.
    assert north[5] > south[5]
    assert north[11] < south[11]


def _half_et0() -> np.ndarray:
    return 0.5 * monthly_et0(_climate([0] * 12)).squeeze().values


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


def test_another_et0_can_be_given_and_replaces_hargreaves():
    # The Hargreaves check counts dry months on Penman-Monteith ET0 with the
    # same rule. Rain of 50 mm a month is dry against 120 mm of ET0, not 80.
    climate = _climate([50.0] * 12)
    month = climate.tmin["month"]
    et0 = xr.DataArray([120.0] * 6 + [80.0] * 6, dims="month", coords={"month": month})
    assert float(dry_months(climate, et0=et0).squeeze()) == 6
