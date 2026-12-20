"""The Hargreaves check's Penman-Monteith against FAO-56's own worked examples
(Allen et al. 1998, Irrigation and Drainage Paper 56, read at fao.org/4/x0490e)."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.core.envelope.water_balance import MID_MONTH_DAY, extraterrestrial_radiation
from scripts import check_et0
from scripts.check_et0 import (
    clear_sky_radiation,
    input_filenames,
    monthly_penman_monteith,
    penman_monteith_et0,
    psychrometric_constant,
    soil_heat_flux,
    wind_at_2m,
)


def test_example_17_bangkok_april_mean_monthly_data():
    # Example 17: 13°44'N, 2 m; Tmax 34.8, Tmin 25.6 °C; ea 2.85 kPa; u2 2 m/s;
    # Ra 38.06 and Rs 22.65 MJ m-2 day-1 (from 8.5 h of sunshine); G 0.14 (March
    # 29.2 °C, April 30.2 °C, Eq. 44). "ETo = (3.97 + 1.75) = 5.72 mm/day".
    et0 = penman_monteith_et0(
        tmin=25.6, tmax=34.8, rs=22.65, u2=2.0, ea=2.85, elevation_m=2.0, ra=38.06, g=0.14
    )
    assert et0 == pytest.approx(5.72, abs=0.02)


def test_example_17_without_its_soil_heat_flux_is_higher():
    # G is subtracted from net radiation, so leaving it out must raise ET0 by
    # 0.408 x 0.14 x 0.685 (Example 17's radiation weight), about 0.04 mm/day.
    args = dict(tmin=25.6, tmax=34.8, rs=22.65, u2=2.0, ea=2.85, elevation_m=2.0, ra=38.06)
    gain = penman_monteith_et0(**args, g=0.0) - penman_monteith_et0(**args, g=0.14)
    assert gain == pytest.approx(0.408 * 0.14 * 0.685, abs=0.002)


def test_example_2_pressure_and_psychrometric_constant_at_1800_m():
    # Example 2: "P = 101.3 [(293 - (0.0065) 1800)/293]^5.26 = 81.8 kPa",
    # "g = 0.665 x 10^-3 (81.8) = 0.054 kPa/°C".
    assert psychrometric_constant(1800.0) == pytest.approx(0.054, abs=0.0005)


def test_example_14_wind_at_10_m_converts_to_2_m():
    # Example 14: 3.2 m/s measured at 10 m gives 2.4 m/s at 2 m (factor 0.75, Eq. 47).
    assert wind_at_2m(3.2, 10.0) == pytest.approx(2.4, abs=0.01)


def test_wind_already_at_2_m_is_unchanged():
    assert wind_at_2m(3.2, 2.0) == 3.2


def _months(values):
    return xr.DataArray(np.array(values, dtype=float), dims="month", coords={"month": range(1, 13)})


def test_soil_heat_flux_uses_the_months_either_side():
    # Eq. 43: G(month i) = 0.07 (T(i+1) - T(i-1)). April from March 14.1 and May 18.8.
    t = _months([10, 12, 14.1, 16, 18.8, 21, 23, 23, 21, 18, 14, 11])
    assert float(soil_heat_flux(t).sel(month=4)) == pytest.approx(0.07 * (18.8 - 14.1))


def test_soil_heat_flux_wraps_around_the_year():
    # January's neighbours are December and February.
    t = _months([10, 12, 14, 16, 18, 21, 23, 23, 21, 18, 14, 8])
    assert float(soil_heat_flux(t).sel(month=1)) == pytest.approx(0.07 * (12 - 8))
    assert float(soil_heat_flux(t).sel(month=12)) == pytest.approx(0.07 * (10 - 14))


def _cell(values, lat=13.73):
    data = np.array(values, dtype=float).reshape(12, 1, 1)
    return xr.DataArray(
        data, dims=("month", "y", "x"), coords={"month": range(1, 13), "y": [lat], "x": [100.5]}
    )


def test_monthly_totals_use_worldclim_units_and_the_days_of_each_month():
    # A climate that never changes has no soil heat flux; WorldClim gives srad
    # in kJ m-2 day-1, so 22650 is Example 17's 22.65 MJ.
    climate = MonthlyClimate(tmin=_cell([25.6] * 12), tmax=_cell([34.8] * 12), prec=_cell([0] * 12))
    totals = monthly_penman_monteith(
        climate,
        srad=_cell([22650] * 12),
        wind=_cell([2.0] * 12),
        vapr=_cell([2.85] * 12),
        elevation=xr.DataArray([[2.0]], dims=("y", "x"), coords={"y": [13.73], "x": [100.5]}),
        wind_height_m=2.0,
    )
    april_rate = penman_monteith_et0(
        tmin=25.6,
        tmax=34.8,
        rs=22.65,
        u2=2.0,
        ea=2.85,
        elevation_m=2.0,
        ra=extraterrestrial_radiation(13.73, 105),
        g=0.0,
    )
    assert float(totals.sel(month=4).squeeze()) == pytest.approx(april_rate * 30)


def test_negative_demand_in_a_dark_cold_winter_is_floored_at_zero():
    # At 60°N in mid-December, at -32 °C under a nearly clear sky (1.5 MJ), net
    # radiation is well below zero and Eq. 6 goes negative: there is no demand.
    december = dict(tmin=-35.0, tmax=-30.0, rs=1.5, u2=1.0, ea=0.03, elevation_m=0.0, g=0.0)
    assert penman_monteith_et0(**december, ra=extraterrestrial_radiation(60.0, 349)) < 0
    climate = MonthlyClimate(
        tmin=_cell([-35] * 12, 60), tmax=_cell([-30] * 12, 60), prec=_cell([0] * 12, 60)
    )
    totals = monthly_penman_monteith(
        climate,
        srad=_cell([1500] * 12, 60),
        wind=_cell([1.0] * 12, 60),
        vapr=_cell([0.03] * 12, 60),
        elevation=xr.DataArray([[0.0]], dims=("y", "x"), coords={"y": [60], "x": [100.5]}),
        wind_height_m=2.0,
    )
    assert float(totals.sel(month=12).squeeze()) == 0.0


def test_the_inputs_are_twelve_months_of_radiation_wind_and_vapour_pressure():
    names = input_filenames("10m")
    assert len(names) == 36
    for variable in ("srad", "wind", "vapr"):
        assert f"wc2.1_10m_{variable}_01.tif" in names
        assert f"wc2.1_10m_{variable}_12.tif" in names


def test_download_fetches_each_variable_zip_once(tmp_path: Path, monkeypatch):
    fetched = []
    monkeypatch.setattr(
        check_et0, "_download_and_extract", lambda url, members, dest_dir: fetched.append(url)
    )
    check_et0.download_inputs(tmp_path)
    assert fetched == [
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_srad.zip",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_wind.zip",
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_vapr.zip",
    ]


def test_download_skips_files_already_present(tmp_path: Path, monkeypatch):
    for name in input_filenames("10m"):
        (tmp_path / name).touch()
    fetched = []
    monkeypatch.setattr(
        check_et0, "_download_and_extract", lambda url, members, dest_dir: fetched.append(url)
    )
    check_et0.download_inputs(tmp_path)
    assert fetched == []


def test_running_without_the_inputs_says_how_to_get_them(tmp_path: Path):
    with pytest.raises(SystemExit, match="--download"):
        check_et0.main(["ethiopia"], data_dir=tmp_path)


def test_clear_sky_radiation_rises_with_altitude():
    # Eq. 37, as Example 17 applies it: "Rso = (0.75 + 2(2)/100000) 38.06 = 28.54".
    assert clear_sky_radiation(38.06, 2.0) == pytest.approx(28.54, abs=0.01)
    assert clear_sky_radiation(10.0, 1000.0) == pytest.approx(7.7)


def test_sunshine_beyond_clear_sky_counts_as_clear_sky_for_longwave():
    # Rs/Rso is capped at 1 (Eq. 39). Above Example 17's clear-sky 28.54 MJ,
    # more sunshine adds only net shortwave: 0.77 MJ per MJ, weighted 0.408 x 0.685.
    args = dict(tmin=25.6, tmax=34.8, u2=2.0, ea=2.85, elevation_m=2.0, ra=38.06, g=0.14)
    gain = penman_monteith_et0(**args, rs=30.0) - penman_monteith_et0(**args, rs=29.0)
    assert gain == pytest.approx(0.408 * 0.685 * 0.77, abs=0.002)


def test_each_month_is_its_mid_month_rate_times_its_days():
    climate = MonthlyClimate(tmin=_cell([25.6] * 12), tmax=_cell([34.8] * 12), prec=_cell([0] * 12))
    totals = monthly_penman_monteith(
        climate,
        srad=_cell([22650] * 12),
        wind=_cell([2.0] * 12),
        vapr=_cell([2.85] * 12),
        elevation=xr.DataArray([[2.0]], dims=("y", "x"), coords={"y": [13.73], "x": [100.5]}),
        wind_height_m=2.0,
    )
    days = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    for month, (mid, length) in enumerate(zip(MID_MONTH_DAY, days), start=1):
        rate = penman_monteith_et0(
            tmin=25.6,
            tmax=34.8,
            rs=22.65,
            u2=2.0,
            ea=2.85,
            elevation_m=2.0,
            ra=extraterrestrial_radiation(13.73, mid),
            g=0.0,
        )
        assert float(totals.sel(month=month).squeeze()) == pytest.approx(rate * length)


def test_download_refetches_a_variable_with_any_month_missing(tmp_path: Path, monkeypatch):
    names = input_filenames("10m")
    for name in names:
        if "_srad_" in name or name == "wc2.1_10m_wind_01.tif":
            (tmp_path / name).touch()
    fetched = []
    monkeypatch.setattr(
        check_et0, "_download_and_extract", lambda url, members, dest_dir: fetched.append(url)
    )
    check_et0.download_inputs(tmp_path)
    assert [url.rsplit("_", 1)[1] for url in fetched] == ["wind.zip", "vapr.zip"]
