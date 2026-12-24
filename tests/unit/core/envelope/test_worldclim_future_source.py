"""
Tests for WorldClimFutureSource: WorldClim 2.1 CMIP6 downscaled monthly projections.

Synthetic 12-band GeoTIFFs use WorldClim's own file names
(wc2.1_10m_{tmin|tmax|prec}_{GCM}_{ssp}_{period}.tif), band N = month N.
Variables are computed from the months with the same calculators as the
baseline, per model, then averaged across models.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)

FLAT = [20.0] * 12


def _time_range(scenario: str | None = "ssp245", horizon_year: int | None = 2060) -> TimeRange:
    return TimeRange(
        start=datetime(2015, 1, 1),
        end=datetime(2100, 12, 31),
        scenario=scenario,
        horizon_year=horizon_year,
    )


def _write_12(path: Path, months: list[float], nan_cols: int = 0) -> None:
    """Write a 12-band GeoTIFF over lon 30–50, lat -5–20; band N holds months[N-1]."""
    height, width = 25, 20
    data = np.stack([np.full((height, width), v, "float32") for v in months])
    data[:, :, :nan_cols] = np.nan
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=12,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, width, height),
        nodata=np.nan,
    ) as dst:
        dst.write(data)


def _write_model(
    future: Path,
    gcm: str,
    *,
    tmin: list[float] = FLAT,
    tmax: list[float] = FLAT,
    prec: list[float] = FLAT,
    ssp: str = "ssp245",
    period: str = "2041-2060",
    nan_cols: int = 0,
) -> None:
    for variable, months in (("tmin", tmin), ("tmax", tmax), ("prec", prec)):
        _write_12(future / f"wc2.1_10m_{variable}_{gcm}_{ssp}_{period}.tif", months, nan_cols)


def _write_elevation(baseline_dir: Path, value: float) -> None:
    height, width = 25, 20
    with rasterio.open(
        baseline_dir / "wc2.1_10m_elev.tif",
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, width, height),
    ) as dst:
        dst.write(np.full((1, height, width), value, "float32"))


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    future = tmp_path / "future"
    baseline = tmp_path / "baseline"
    future.mkdir()
    baseline.mkdir()
    return future, baseline


def _make_source(future: Path, baseline: Path, gcms: list[str]):
    from groundshift.core.envelope.worldclim_future_source import WorldClimFutureSource

    return WorldClimFutureSource(future, baseline, gcms=gcms)


def test_the_models_are_computed_at_the_same_time(dirs):
    # Each model's months are scored in its own thread, then averaged in model order.
    import threading

    from groundshift.core.envelope.monthly import Calculator

    gcms = ["MRI-ESM2-0", "MIROC6", "UKESM1-0-LL"]
    for i, gcm in enumerate(gcms):
        _write_model(dirs[0], gcm, tmin=[10.0 + i] * 12, tmax=[20.0 + i] * 12)
    together = threading.Barrier(len(gcms), timeout=10)

    def mean_once_all_are_running(climate):
        together.wait()  # raises BrokenBarrierError if the models run one by one
        return climate.tavg.mean("month")

    calculator = Calculator(mean_once_all_are_running, "mean temperature")
    result = _make_source(*dirs, gcms=gcms).compute(calculator, REGION, _time_range())
    assert float(result.mean()) == pytest.approx(16.0)


def test_the_models_are_averaged_in_their_order_whichever_finishes_first(dirs):
    # Floating-point sums depend on their order: 1 + 1e16 - 1e16 is 0, but
    # -1e16 + 1e16 + 1 is 1. Averaged in model order, as one at a time would.
    from groundshift.core.envelope.monthly import Calculator

    gcms = ["MRI-ESM2-0", "MIROC6", "UKESM1-0-LL"]
    for gcm, value in zip(gcms, (1.0, 1e16, -1e16), strict=True):
        _write_model(dirs[0], gcm, tmin=[value] * 12)
    calculator = Calculator(lambda climate: climate.tmin.max("month"), "warmest minimum")
    result = _make_source(*dirs, gcms=gcms).compute(calculator, REGION, _time_range())
    assert float(result.max()) == 0.0


def _fetch(dirs, gcms, variable, time_range=None) -> float:
    result = _make_source(*dirs, gcms=gcms).fetch(variable, REGION, time_range or _time_range())
    return float(result.mean())


# --- degenerate and invalid input -------------------------------------------


def test_no_climate_models_is_rejected(dirs):
    with pytest.raises(ValueError, match="at least one climate model"):
        _make_source(*dirs, gcms=[])


def test_missing_model_file_raises_file_not_found_naming_the_file(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(FileNotFoundError, match="MRI-ESM2-0_ssp245_2041-2060"):
        source.fetch("mean_annual_temp_c", REGION, _time_range())


def test_missing_model_file_names_the_download_command(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(FileNotFoundError, match="download_worldclim_future.py"):
        source.fetch("mean_annual_temp_c", REGION, _time_range())


def test_scenario_is_required(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(ValueError, match="scenario"):
        source.fetch("mean_annual_temp_c", REGION, _time_range(scenario=None))


def test_horizon_year_is_required(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(ValueError, match="horizon_year"):
        source.fetch("mean_annual_temp_c", REGION, _time_range(horizon_year=None))


def test_horizon_that_is_not_a_period_end_year_is_rejected(dirs):
    # WorldClim publishes 20-year periods ending 2040, 2060, 2080, 2100.
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(ValueError, match="2040, 2060, 2080, 2100"):
        source.fetch("mean_annual_temp_c", REGION, _time_range(horizon_year=2050))


def test_unknown_variable_raises_key_error(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    with pytest.raises(KeyError):
        source.fetch("soil_ph", REGION, _time_range())


# --- reading the right data ---------------------------------------------------


def test_is_a_climate_data_source(dirs):
    assert isinstance(_make_source(*dirs, gcms=["MRI-ESM2-0"]), ClimateDataSource)


def test_mean_annual_temperature_is_the_mean_of_monthly_midpoints(dirs):
    _write_model(dirs[0], "MRI-ESM2-0", tmin=[15.0] * 12, tmax=[32.0] * 12)
    assert _fetch(dirs, ["MRI-ESM2-0"], "mean_annual_temp_c") == pytest.approx(23.5)


def test_annual_precipitation_is_the_sum_of_the_months(dirs):
    _write_model(dirs[0], "MRI-ESM2-0", prec=[100.0] * 6 + [50.0] * 6)
    assert _fetch(dirs, ["MRI-ESM2-0"], "annual_precipitation_mm") == pytest.approx(900.0)


def test_warmest_month_max_is_the_highest_monthly_maximum(dirs):
    _write_model(dirs[0], "MRI-ESM2-0", tmax=[30.0] * 11 + [33.7])
    assert _fetch(dirs, ["MRI-ESM2-0"], "warmest_month_max_temp_c") == pytest.approx(33.7)


def test_warmest_quarter_wraps_around_the_year(dirs):
    # Warmest in Dec-Jan-Feb: only found if quarters wrap from December.
    warm_summer_south = [26.0, 26.0] + [10.0] * 9 + [26.0]
    _write_model(dirs[0], "MRI-ESM2-0", tmin=warm_summer_south, tmax=warm_summer_south)
    assert _fetch(dirs, ["MRI-ESM2-0"], "warmest_quarter_temp_c") == pytest.approx(26.0)


def test_horizon_year_selects_the_period_ending_that_year(dirs):
    # 2100 → 2081–2100. Values differ per file so a wrong period cannot pass.
    _write_model(dirs[0], "MRI-ESM2-0", tmax=[20.0] * 12, ssp="ssp585", period="2041-2060")
    _write_model(dirs[0], "MRI-ESM2-0", tmax=[25.0] * 12, ssp="ssp585", period="2081-2100")
    result = _fetch(dirs, ["MRI-ESM2-0"], "warmest_month_max_temp_c", _time_range("ssp585", 2100))
    assert result == pytest.approx(25.0)


def test_several_models_are_averaged(dirs):
    _write_model(dirs[0], "MRI-ESM2-0", tmax=[20.0] * 12)
    _write_model(dirs[0], "UKESM1-0-LL", tmax=[24.0] * 12)
    result = _fetch(dirs, ["MRI-ESM2-0", "UKESM1-0-LL"], "warmest_month_max_temp_c")
    assert result == pytest.approx(22.0)


def test_each_model_computes_its_variables_before_models_are_averaged(dirs):
    # One model peaks in January, the other in July. Each model's warmest
    # month is 30 °C, so the ensemble's is 30 °C. Averaging the months first
    # would flatten both peaks into 20 °C and report a warmest month that no
    # model projects.
    jan_peak = [30.0] + [10.0] * 11
    jul_peak = [10.0] * 6 + [30.0] + [10.0] * 5
    _write_model(dirs[0], "MRI-ESM2-0", tmax=jan_peak)
    _write_model(dirs[0], "UKESM1-0-LL", tmax=jul_peak)
    result = _fetch(dirs, ["MRI-ESM2-0", "UKESM1-0-LL"], "warmest_month_max_temp_c")
    assert result == pytest.approx(30.0)


def test_nodata_is_nan_and_a_cell_missing_in_any_model_stays_nan(dirs):
    # If one model has no value, averaging the others would quietly change
    # which models the cell represents. Keep it NaN instead.
    _write_model(dirs[0], "MRI-ESM2-0", tmax=[20.0] * 12, nan_cols=10)
    _write_model(dirs[0], "UKESM1-0-LL", tmax=[24.0] * 12)
    values = (
        _make_source(*dirs, gcms=["MRI-ESM2-0", "UKESM1-0-LL"])
        .fetch("warmest_month_max_temp_c", REGION, _time_range())
        .values
    )
    assert np.isnan(values).any()
    assert np.nanmin(values) == pytest.approx(22.0)


def test_altitude_comes_from_the_baseline_and_ignores_scenario(dirs):
    # Elevation does not change with climate; it is read from WorldClim's
    # baseline elevation file, so no future file is needed for it.
    _write_elevation(dirs[1], 1650.0)
    result = _fetch(dirs, ["MRI-ESM2-0"], "altitude_m", _time_range("ssp585", 2100))
    assert result == pytest.approx(1650.0)


def _write_baseline_month(baseline_dir: Path, variable: str, month: int, value: float) -> None:
    height, width = 25, 20
    with rasterio.open(
        baseline_dir / f"wc2.1_10m_{variable}_{month:02d}.tif", "w", driver="GTiff",
        height=height, width=width, count=1, dtype="float32", crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, width, height),
    ) as dst:  # fmt: skip
        dst.write(np.full((1, height, width), value, "float32"))


def test_relative_humidity_is_held_at_the_baseline_normals(dirs):
    # Projections carry no humidity: the 1970-2000 normals' relative humidity
    # serves every scenario and period (core/envelope/humidity.py).
    for month in range(1, 13):
        _write_baseline_month(dirs[1], "vapr", month, 1.779)
        _write_baseline_month(dirs[1], "tmin", month, 18.0)
        _write_baseline_month(dirs[1], "tmax", month, 25.0)
    for scenario, horizon in (("ssp245", 2060), ("ssp585", 2100)):
        rh = _fetch(
            dirs, ["MRI-ESM2-0"], "relative_humidity_fraction", _time_range(scenario, horizon)
        )
        assert rh == pytest.approx(0.68, abs=1e-3)


def test_provenance_names_held_humidity_only_when_scored(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    assert "held for every period" in source.provenance_for(
        ["relative_humidity_lowest_month_fraction"]
    )
    assert "humidity" not in source.provenance_for(["mean_annual_temp_c"])


def test_fetch_clips_to_region_with_y_x_dims(dirs):
    _write_model(dirs[0], "MRI-ESM2-0")
    result = _make_source(*dirs, gcms=["MRI-ESM2-0"]).fetch(
        "mean_annual_temp_c", REGION, _time_range()
    )
    assert isinstance(result, xr.DataArray)
    assert set(result.dims) == {"y", "x"}
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


# --- shared names (ingest and CLI use these, so they cannot drift) ------------


def test_filenames_are_the_worldclim_files_the_source_reads(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    assert source.filenames("MRI-ESM2-0", "ssp585", 2100) == [
        "wc2.1_10m_tmin_MRI-ESM2-0_ssp585_2081-2100.tif",
        "wc2.1_10m_tmax_MRI-ESM2-0_ssp585_2081-2100.tif",
        "wc2.1_10m_prec_MRI-ESM2-0_ssp585_2081-2100.tif",
    ]


def test_default_models_are_four_gaez_v5_models_plus_miroc6():
    # FAO GAEZ v5 uses five ISIMIP3b CMIP6 models. WorldClim publishes no
    # usable files for one of them, GFDL-ESM4 (no SSP2-4.5; precipitation only
    # for SSP5-8.5). MIROC6 replaces it: about the same climate sensitivity
    # (~2.6 °C), so the set keeps its balance instead of tilting warm. A
    # single model is not the default: UKESM1-0-LL alone runs hot (~5.3 °C).
    from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS

    assert DEFAULT_GCMS == [
        "IPSL-CM6A-LR",
        "MIROC6",
        "MPI-ESM1-2-HR",
        "MRI-ESM2-0",
        "UKESM1-0-LL",
    ]


def test_unknown_variable_raises_unsupported_variable_error(dirs):
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    with pytest.raises(UnsupportedVariableError):
        _make_source(*dirs, gcms=["MRI-ESM2-0"]).fetch("soil_ph", REGION, _time_range())


_ALTITUDE = "; altitude from WorldClim 2.1 elevation (10m)"
_HUMIDITY = (
    "; relative humidity from WorldClim 2.1 vapour pressure and minimum and maximum "
    "temperature, 1970-2000 normals (10m), by FAO-56 Eqs. 11, 12 and 19 (Allen et al. "
    "1998), held for every period: WorldClim's historical weather and projections carry "
    "no humidity"
)


def test_provenance_names_one_model(dirs):
    assert _make_source(*dirs, gcms=["MRI-ESM2-0"]).provenance() == (
        "WorldClim 2.1 CMIP6 downscaled projections, 1 model: MRI-ESM2-0" + _ALTITUDE + _HUMIDITY
    )


def test_provenance_names_every_model_averaged(dirs):
    assert _make_source(*dirs, gcms=["MRI-ESM2-0", "MIROC6"]).provenance() == (
        "WorldClim 2.1 CMIP6 downscaled projections, mean of 2 models: MRI-ESM2-0, MIROC6"
        + _ALTITUDE
        + _HUMIDITY
    )


# --- derived variables from the run's calculator settings -------------------


def _rainless_months():
    from groundshift.core.envelope.monthly import BIOCLIM, Calculator

    return {
        **BIOCLIM,
        "dry_months": Calculator(
            lambda c: (c.prec < 1).sum("month").astype("float64"), "months without rain"
        ),
    }


def _source_with_calculators(dirs, gcms):
    from groundshift.core.envelope.worldclim_future_source import WorldClimFutureSource

    return WorldClimFutureSource(*dirs, gcms=gcms, calculators=_rainless_months())


def test_derived_variables_are_computed_per_model_then_averaged(dirs):
    _write_model(dirs[0], "MRI-ESM2-0", prec=[0.0] * 12)
    _write_model(dirs[0], "UKESM1-0-LL", prec=[20.0] * 12)
    source = _source_with_calculators(dirs, ["MRI-ESM2-0", "UKESM1-0-LL"])
    result = source.fetch("dry_months", REGION, _time_range())
    assert float(result.mean()) == pytest.approx(6.0)


def test_without_calculator_settings_a_derived_variable_is_unsupported(dirs):
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    _write_model(dirs[0], "MRI-ESM2-0")
    with pytest.raises(UnsupportedVariableError, match="dry_months"):
        _make_source(*dirs, gcms=["MRI-ESM2-0"]).fetch("dry_months", REGION, _time_range())


def test_provenance_states_each_derived_variables_definition(dirs):
    assert _source_with_calculators(dirs, ["MRI-ESM2-0"]).provenance() == (
        "WorldClim 2.1 CMIP6 downscaled projections, 1 model: MRI-ESM2-0; "
        "dry_months: months without rain" + _ALTITUDE + _HUMIDITY
    )


def test_a_crop_calculator_runs_per_model_before_models_are_averaged(dirs):
    # Same rule as named variables: each model's warmest month, then the mean.
    from groundshift.core.envelope.monthly import Calculator

    jan_peak = [30.0] + [10.0] * 11
    jul_peak = [10.0] * 6 + [30.0] + [10.0] * 5
    _write_model(dirs[0], "MRI-ESM2-0", tmax=jan_peak)
    _write_model(dirs[0], "UKESM1-0-LL", tmax=jul_peak)
    warmest = Calculator(lambda c: c.tmax.max("month"), "warmest month, for the test")
    source = _make_source(*dirs, gcms=["MRI-ESM2-0", "UKESM1-0-LL"])
    assert float(source.compute(warmest, REGION, _time_range()).mean()) == pytest.approx(30.0)


def test_provenance_for_leaves_out_definitions_of_variables_not_scored(dirs):
    source = _source_with_calculators(dirs, ["MRI-ESM2-0"])
    assert source.provenance_for(["mean_annual_temp_c"]) == (
        "WorldClim 2.1 CMIP6 downscaled projections, 1 model: MRI-ESM2-0"
    )
    scored = ["dry_months", "altitude_m", "relative_humidity_fraction"]
    assert source.provenance_for(scored) == source.provenance()


def test_provenance_names_the_altitude_when_it_is_scored(dirs):
    # Altitude comes from the baseline's elevation, not the projections: say so,
    # as the baseline source does.
    source = _source_with_calculators(dirs, ["MRI-ESM2-0"])
    assert source.provenance_for(["altitude_m"]).endswith(_ALTITUDE)
    assert "altitude" not in source.provenance_for(["mean_annual_temp_c"])
    assert "altitude from" in source.provenance()


def test_provenance_names_et0_only_when_the_crop_reads_it(dirs):
    from groundshift.core.envelope.et0 import REFERENCE_ET0, Hargreaves
    from groundshift.core.envelope.worldclim_future_source import WorldClimFutureSource

    source = WorldClimFutureSource(*dirs, gcms=["MRI-ESM2-0"], et0=Hargreaves())
    assert "ET0 by Hargreaves" in source.provenance_for(["mean_annual_temp_c", REFERENCE_ET0])
    assert "ET0" not in source.provenance_for(["mean_annual_temp_c"])
