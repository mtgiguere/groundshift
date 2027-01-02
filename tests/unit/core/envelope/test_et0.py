"""Reference evapotranspiration (ET0): one method for a run, for everything that uses it.

The equations are FAO-56's (Allen et al. 1998, Irrigation and Drainage Paper
56, read at fao.org/4/x0490e) and the expected values its own worked examples:
Penman-Monteith (Eq. 6), the default, and Hargreaves (Eq. 52), temperature only.
Extraterrestrial radiation is Eqs. 21-25, on the 15th of each month as FAO-56's
Annex 2 tables are.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.et0 import (
    MID_MONTH_DAY,
    Et0Setting,
    Hargreaves,
    PenmanMonteith,
    PenmanMonteithData,
    PenmanMonteithInputs,
    WorldClimPenmanMonteithData,
    clear_sky_radiation,
    extraterrestrial_radiation,
    hargreaves_et0,
    hargreaves_monthly,
    penman_monteith_et0,
    penman_monteith_monthly,
    psychrometric_constant,
    reference_et0,
    soil_heat_flux,
    wind_at_2m,
)
from groundshift.core.envelope.humidity import saturation_vapour_pressure
from groundshift.core.envelope.monthly import MonthlyClimate
from groundshift.models.bounding_box import BoundingBox
from tests.unit.core.envelope.climate_factory import months_on_cell

_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_REGION = BoundingBox(min_lon=100.0, min_lat=13.0, max_lon=101.0, max_lat=14.0)

# --- Extraterrestrial radiation ------------------------------------------------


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


# --- Hargreaves (Eq. 52) ------------------------------------------------------


def test_hargreaves_gives_fao_56s_example_20():
    # Lyon in July, 45°43'N: Tmin 14.8, Tmax 26.6 °C, Ra 40.55 MJ m-2 day-1. "the
    # Hargreaves equation (Equation 52) predicts ETo = 5.0 mm/day".
    assert hargreaves_et0(14.8, 26.6, 0.408 * 40.55) == pytest.approx(5.0, abs=0.05)


def test_hargreaves_never_negative_in_extreme_cold():
    # Below -17.8 °C mean the equation turns negative; there is no evaporative
    # demand to speak of, so it is zero.
    assert hargreaves_et0(-40.0, -30.0, 5.0) == 0.0


def _cell(values, latitude: float = 13.73) -> xr.DataArray:
    return months_on_cell(values, y=latitude, x=100.5)


def _grid(value, latitude: float = 13.73) -> xr.DataArray:
    return xr.DataArray([[value]], dims=("y", "x"), coords={"y": [latitude], "x": [100.5]})


_TMIN = [10, 11, 12, 12, 12, 11, 10, 10, 10, 10, 10, 9]
_TMAX = [24, 25, 26, 25, 25, 23, 20, 20, 22, 23, 23, 23]


def _climate(tmin=_TMIN, tmax=_TMAX, latitude: float = 9.0) -> MonthlyClimate:
    return MonthlyClimate(
        tmin=_cell(tmin, latitude), tmax=_cell(tmax, latitude), prec=_cell([0] * 12, latitude)
    )


def test_hargreaves_over_a_july_in_lyon():
    # FAO-56's Example 20 again, from its latitude: 5.0 mm/day over 31 days.
    lyon = hargreaves_monthly(_climate([14.8] * 12, [26.6] * 12, latitude=45.72)).squeeze().values
    assert lyon[6] == pytest.approx(5.0 * 31, abs=0.05 * 31)


def test_hargreaves_months_are_the_daily_rate_on_the_15th_times_the_days_in_the_month():
    et0 = hargreaves_monthly(_climate()).squeeze().values
    for i in range(12):
        ra_mm = 0.408 * extraterrestrial_radiation(9.0, MID_MONTH_DAY[i])
        assert et0[i] == pytest.approx(hargreaves_et0(_TMIN[i], _TMAX[i], ra_mm) * _DAYS[i])


def test_hargreaves_months_use_each_cells_own_latitude():
    north = hargreaves_monthly(_climate(latitude=9.0)).squeeze().values
    south = hargreaves_monthly(_climate(latitude=-9.0)).squeeze().values
    # Same temperatures, opposite seasons of sunshine.
    assert north[5] > south[5]
    assert north[11] < south[11]


# --- Penman-Monteith (Eq. 6) --------------------------------------------------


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


def test_eq_47_gives_fao_56s_tabled_factors_to_three_decimals():
    # FAO-56 Annex 2, Table 2.9 (Eq. 47): wind measured at 10 m is multiplied by
    # 0.748 to give wind at 2 m; at 3 m by 0.921, at 5 m by 0.838.
    assert wind_at_2m(1.0, 10.0) == pytest.approx(0.748, abs=0.0005)
    assert wind_at_2m(1.0, 3.0) == pytest.approx(0.921, abs=0.0005)
    assert wind_at_2m(1.0, 5.0) == pytest.approx(0.838, abs=0.0005)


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


def _bangkok(radiation=22.65, wind=2.0, rh=None, elevation=2.0, latitude=13.73):
    # Example 17's April every month: ea 2.85 kPa as a relative humidity.
    es = (saturation_vapour_pressure(34.8) + saturation_vapour_pressure(25.6)) / 2
    return PenmanMonteithInputs(
        radiation=_cell([radiation] * 12, latitude),
        wind_2m=_cell([wind] * 12, latitude),
        relative_humidity=_cell([2.85 / es if rh is None else rh] * 12, latitude),
        elevation=_grid(elevation, latitude),
    )


def _constant(tmin=25.6, tmax=34.8, latitude=13.73) -> MonthlyClimate:
    return MonthlyClimate(
        tmin=_cell([tmin] * 12, latitude),
        tmax=_cell([tmax] * 12, latitude),
        prec=_cell([0] * 12, latitude),
    )


def test_each_month_is_its_mid_month_rate_times_its_days():
    # A climate that never changes has no soil heat flux.
    totals = penman_monteith_monthly(_constant(), _bangkok())
    for month, (mid, length) in enumerate(zip(MID_MONTH_DAY, _DAYS), start=1):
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


def test_held_relative_humidity_follows_the_periods_own_temperatures():
    # Held relative humidity, not vapour pressure: 2 °C warmer at the same RH has
    # ea = RH x es of the warmer temperatures (FAO-56 Eqs. 11, 12, 19).
    inputs = _bangkok()
    warmer = penman_monteith_monthly(_constant(27.6, 36.8), inputs).sel(month=4).squeeze()
    rh = float(inputs.relative_humidity.isel(month=0).squeeze())
    ea = rh * (saturation_vapour_pressure(36.8) + saturation_vapour_pressure(27.6)) / 2
    rate = penman_monteith_et0(
        tmin=27.6,
        tmax=36.8,
        rs=22.65,
        u2=2.0,
        ea=ea,
        elevation_m=2.0,
        ra=extraterrestrial_radiation(13.73, 105),
        g=0.0,
    )
    assert float(warmer) == pytest.approx(rate * 30)


def test_negative_demand_in_a_dark_cold_winter_is_floored_at_zero():
    # At 60°N in mid-December, at -32 °C under a nearly clear sky (1.5 MJ), net
    # radiation is well below zero and Eq. 6 goes negative: there is no demand.
    december = dict(tmin=-35.0, tmax=-30.0, rs=1.5, u2=1.0, ea=0.03, elevation_m=0.0, g=0.0)
    assert penman_monteith_et0(**december, ra=extraterrestrial_radiation(60.0, 349)) < 0
    inputs = _bangkok(radiation=1.5, wind=1.0, rh=0.9, elevation=0.0, latitude=60.0)
    totals = penman_monteith_monthly(_constant(-35.0, -30.0, latitude=60.0), inputs)
    assert float(totals.sel(month=12).squeeze()) == 0.0


def test_where_the_sun_does_not_rise_there_is_no_demand_as_hargreaves_has_none():
    # 80°N in December: Ra = 0, so Rs/Rso (Eq. 39) is undefined; ET0 is 0, as
    # Hargreaves gives where Ra is 0.
    inputs = _bangkok(radiation=0.0, wind=3.0, rh=0.8, elevation=0.0, latitude=80.0)
    totals = penman_monteith_monthly(_constant(-30.0, -25.0, latitude=80.0), inputs)
    assert float(totals.sel(month=12).squeeze()) == 0.0
    assert np.isfinite(totals.values).all()


def test_a_cell_missing_an_input_has_no_et0():
    inputs = _bangkok()
    gap = PenmanMonteithInputs(
        radiation=inputs.radiation,
        wind_2m=inputs.wind_2m.where(False),
        relative_humidity=inputs.relative_humidity,
        elevation=inputs.elevation,
    )
    assert np.isnan(penman_monteith_monthly(_constant(), gap).values).all()


# --- A climate carries its run's ET0 -----------------------------------------


def test_a_climate_carries_the_et0_its_source_gave_it():
    climate = _constant()
    et0 = hargreaves_monthly(climate)
    assert climate.et0 is None
    with_et0 = climate.with_et0(et0)
    assert reference_et0(with_et0) is et0
    assert with_et0.tmin is climate.tmin


def test_a_climate_without_et0_is_refused_by_name():
    # Never a silent default: a projection on another ET0 than its baseline would
    # measure the change of method, not of climate.
    with pytest.raises(ValueError, match="climate_variables.yaml"):
        reference_et0(_constant())


def test_a_climates_et0_has_twelve_months():
    climate = _constant()
    with pytest.raises(ValueError, match="12 months"):
        climate.with_et0(hargreaves_monthly(climate).isel(month=slice(0, 6)))


class _Data(PenmanMonteithData):
    def __init__(self, inputs):
        self.inputs = inputs
        self.regions = []

    def read(self, region):
        self.regions.append(region)
        return self.inputs

    def provenance(self):
        return "radiation, wind and humidity from somewhere"


def test_hargreaves_method_needs_only_the_climate():
    climate = _constant()
    method = Hargreaves()
    assert method.monthly(climate, _REGION).equals(hargreaves_monthly(climate))
    assert method.provenance().startswith("ET0 by Hargreaves (FAO-56 Eq. 52)")
    assert "rate on the 15th times its days (Ra by FAO-56 Eqs. 21-25)" in method.provenance()


def test_penman_monteith_method_reads_its_data_for_the_region():
    climate = _constant()
    data = _Data(_bangkok())
    method = PenmanMonteith(data)
    expected = penman_monteith_monthly(climate, data.inputs)
    assert method.monthly(climate, _REGION).equals(expected)
    assert data.regions == [_REGION]
    assert method.provenance().startswith(
        "ET0 by Penman-Monteith (FAO-56 Eq. 6; net radiation Eqs. 37-40, soil heat flux Eq. 43)"
    )
    assert "rate on the 15th times its days" in method.provenance()
    assert method.provenance().endswith("from somewhere")


def test_penman_monteith_refuses_data_on_another_grid():
    data = _Data(_bangkok(latitude=14.0))
    with pytest.raises(ValueError, match="grid"):
        PenmanMonteith(data).monthly(_constant(), _REGION)


# --- The run's setting ---------------------------------------------------------


def test_penman_monteith_setting_states_the_winds_height():
    setting = Et0Setting.from_options({"method": "penman_monteith", "wind_height_m": 10}, "f")
    assert setting == Et0Setting("penman_monteith", 10.0)
    assert "held" in setting.caveat()
    assert "read as 10 m" in setting.caveat()


def test_hargreaves_setting_names_its_weakness():
    setting = Et0Setting.from_options({"method": "hargreaves"}, "f")
    assert setting == Et0Setting("hargreaves", None)
    assert "temperature only" in setting.caveat()


def test_the_hargreaves_caveat_reports_the_penman_monteith_check_and_what_it_does():
    # Measured, not only FAO-56's general warning. The figures come from the
    # check script; tests/integration/test_et0_check_real_data.py reruns it.
    caveat = Et0Setting("hargreaves", None).caveat()
    assert "FAO-56 Penman-Monteith" in caveat
    assert "python -m scripts.check_et0" in caveat
    assert "1970-2000" in caveat
    # Running high makes water look scarce everywhere ET0 is read.
    assert "more dry months, more drought stress, a shorter growing period" in caveat


def test_each_setting_runs_its_own_method_on_worldclim(tmp_path):
    assert isinstance(Et0Setting("hargreaves", None).worldclim(tmp_path), Hargreaves)
    method = Et0Setting("penman_monteith", 10.0).worldclim(tmp_path)
    assert isinstance(method, PenmanMonteith)
    assert "read as measured at 10 m" in method.provenance()
    assert "held for every period" in method.provenance()


def _write_layer(path, value):
    import rioxarray  # noqa: F401

    # Two by two cells of 0.5°, centred 13.25-13.75°N, 100.25-100.75°E.
    layer = xr.DataArray(
        np.full((1, 2, 2), value, dtype="float32"),
        dims=("band", "y", "x"),
        coords={"band": [1], "y": [13.75, 13.25], "x": [100.25, 100.75]},
    ).rio.write_crs("EPSG:4326")
    layer.rio.to_raster(path)


def test_worldclim_inputs_are_converted_to_the_equations_units(tmp_path):
    # srad kJ to MJ; wind from 10 m to 2 m (Eq. 47); RH from vapour pressure.
    for month in range(1, 13):
        for variable, value in (("srad", 22650.0), ("wind", 3.2), ("vapr", 2.0)):
            _write_layer(tmp_path / f"wc2.1_10m_{variable}_{month:02d}.tif", value)
        _write_layer(tmp_path / f"wc2.1_10m_tmin_{month:02d}.tif", 20.0)
        _write_layer(tmp_path / f"wc2.1_10m_tmax_{month:02d}.tif", 30.0)
    _write_layer(tmp_path / "wc2.1_10m_elev.tif", 250.0)
    region = BoundingBox(min_lon=100.0, min_lat=13.0, max_lon=101.0, max_lat=14.0)
    inputs = WorldClimPenmanMonteithData(tmp_path, wind_height_m=10.0).read(region)
    es = (saturation_vapour_pressure(30.0) + saturation_vapour_pressure(20.0)) / 2
    assert inputs.radiation.sizes == {"month": 12, "y": 2, "x": 2}
    assert np.allclose(inputs.radiation, 22.65)
    assert np.allclose(inputs.wind_2m, wind_at_2m(3.2, 10.0))
    assert np.allclose(inputs.relative_humidity, 2.0 / es)
    assert np.allclose(inputs.elevation, 250.0)


def test_threads_asking_at_once_read_the_held_inputs_once(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    for month in range(1, 13):
        for variable, value in (("srad", 22650.0), ("wind", 3.2), ("vapr", 2.0)):
            _write_layer(tmp_path / f"wc2.1_10m_{variable}_{month:02d}.tif", value)
        _write_layer(tmp_path / f"wc2.1_10m_tmin_{month:02d}.tif", 20.0)
        _write_layer(tmp_path / f"wc2.1_10m_tmax_{month:02d}.tif", 30.0)
    _write_layer(tmp_path / "wc2.1_10m_elev.tif", 250.0)
    region = BoundingBox(min_lon=100.0, min_lat=13.0, max_lon=101.0, max_lat=14.0)
    data = WorldClimPenmanMonteithData(tmp_path, wind_height_m=10.0)
    reads = []
    original = data._normals.read

    def slow(*a):
        time.sleep(0.1)
        reads.append(a[0])
        return original(*a)

    monkeypatch.setattr(data._normals, "read", slow)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(data.read, [region] * 4))  # raises what a thread raised
    assert sorted(reads) == ["srad", "wind"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "method"),
        ({"method": "thornthwaite"}, "penman_monteith"),
        ({"method": "penman_monteith"}, "wind_height_m"),
        ({"method": "penman_monteith", "wind_height_m": 0}, "wind_height_m"),
        ({"method": "penman_monteith", "wind_height_m": True}, "wind_height_m"),
        ({"method": "hargreaves", "wind_height_m": 10}, "wind_height_m"),
        ({"method": "hargreaves", "colour": "blue"}, "colour"),
    ],
)
def test_a_setting_that_cannot_be_right_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        Et0Setting.from_options(options, "climate_variables.yaml")
