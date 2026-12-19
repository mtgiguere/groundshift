"""
Tests for WorldClimFutureSource: WorldClim 2.1 CMIP6 downscaled bioclim projections.

Synthetic 19-band GeoTIFFs use WorldClim's own file names
(wc2.1_10m_bioc_{GCM}_{ssp}_{period}.tif) and band layout (band N = bio N).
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


def _time_range(scenario: str | None = "ssp245", horizon_year: int | None = 2060) -> TimeRange:
    return TimeRange(
        start=datetime(2015, 1, 1),
        end=datetime(2100, 12, 31),
        scenario=scenario,
        horizon_year=horizon_year,
    )


def _write_bioc(path: Path, band_values: dict[int, float] | None = None, nan_cols: int = 0) -> None:
    """Write a 19-band bioclim GeoTIFF over lon 30–50, lat -5–20.

    Band N holds band_values.get(N, N * 10.0) everywhere, so each band is identifiable.
    The first nan_cols columns are NaN (WorldClim's nodata, e.g. ocean).
    """
    band_values = band_values or {}
    height, width = 25, 20
    data = np.stack(
        [np.full((height, width), band_values.get(n, n * 10.0), "float32") for n in range(1, 20)]
    )
    data[:, :, :nan_cols] = np.nan
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=19,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, width, height),
        nodata=np.nan,
    ) as dst:
        dst.write(data)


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


def _bioc_name(gcm: str, ssp: str = "ssp245", period: str = "2041-2060") -> str:
    return f"wc2.1_10m_bioc_{gcm}_{ssp}_{period}.tif"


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


def test_mean_annual_temperature_is_bioclim_band_1(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {1: 23.5})
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "mean_annual_temp_c", REGION, _time_range()
    )
    assert float(result.mean()) == pytest.approx(23.5)


def test_annual_precipitation_is_bioclim_band_12(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {12: 1450.0})
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "annual_precipitation_mm", REGION, _time_range()
    )
    assert float(result.mean()) == pytest.approx(1450.0)


def test_horizon_year_selects_the_period_ending_that_year(dirs):
    # 2100 → 2081–2100. Values differ per file so a wrong period cannot pass.
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0", "ssp585", "2041-2060"), {1: 20.0})
    _write_bioc(future / _bioc_name("MRI-ESM2-0", "ssp585", "2081-2100"), {1: 25.0})
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "mean_annual_temp_c", REGION, _time_range("ssp585", 2100)
    )
    assert float(result.mean()) == pytest.approx(25.0)


def test_several_models_are_averaged(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {1: 20.0})
    _write_bioc(future / _bioc_name("UKESM1-0-LL"), {1: 24.0})
    result = _make_source(future, baseline, ["MRI-ESM2-0", "UKESM1-0-LL"]).fetch(
        "mean_annual_temp_c", REGION, _time_range()
    )
    assert float(result.mean()) == pytest.approx(22.0)


def test_nodata_is_nan_and_a_cell_missing_in_any_model_stays_nan(dirs):
    # If one model has no value, averaging the others would quietly change
    # which models the cell represents. Keep it NaN instead.
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {1: 20.0}, nan_cols=10)
    _write_bioc(future / _bioc_name("UKESM1-0-LL"), {1: 24.0})
    result = _make_source(future, baseline, ["MRI-ESM2-0", "UKESM1-0-LL"]).fetch(
        "mean_annual_temp_c", REGION, _time_range()
    )
    values = result.values
    assert np.isnan(values).any()
    assert np.nanmin(values) == pytest.approx(22.0)


def test_altitude_comes_from_the_baseline_and_ignores_scenario(dirs):
    # Elevation does not change with climate; it is read from WorldClim's
    # baseline elevation file, so no future file is needed for it.
    future, baseline = dirs
    _write_elevation(baseline, 1650.0)
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "altitude_m", REGION, _time_range("ssp585", 2100)
    )
    assert float(result.mean()) == pytest.approx(1650.0)


def test_fetch_clips_to_region_with_y_x_dims(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"))
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "mean_annual_temp_c", REGION, _time_range()
    )
    assert isinstance(result, xr.DataArray)
    assert set(result.dims) == {"y", "x"}
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


# --- shared names (ingest and CLI use these, so they cannot drift) ------------


def test_filename_is_the_worldclim_file_the_source_reads(dirs):
    source = _make_source(*dirs, gcms=["MRI-ESM2-0"])
    assert source.filename("MRI-ESM2-0", "ssp585", 2100) == (
        "wc2.1_10m_bioc_MRI-ESM2-0_ssp585_2081-2100.tif"
    )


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


def test_warmest_quarter_temperature_is_bioclim_band_10(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {10: 26.1})
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "warmest_quarter_temp_c", REGION, _time_range()
    )
    assert float(result.mean()) == pytest.approx(26.1)


def test_unknown_variable_raises_unsupported_variable_error(dirs):
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    with pytest.raises(UnsupportedVariableError):
        _make_source(*dirs, gcms=["MRI-ESM2-0"]).fetch("soil_ph", REGION, _time_range())


def test_warmest_month_max_temperature_is_bioclim_band_5(dirs):
    future, baseline = dirs
    _write_bioc(future / _bioc_name("MRI-ESM2-0"), {5: 33.7})
    result = _make_source(future, baseline, ["MRI-ESM2-0"]).fetch(
        "warmest_month_max_temp_c", REGION, _time_range()
    )
    assert float(result.mean()) == pytest.approx(33.7)


def test_provenance_names_one_model(dirs):
    assert _make_source(*dirs, gcms=["MRI-ESM2-0"]).provenance() == (
        "WorldClim 2.1 CMIP6 downscaled projections, 1 model: MRI-ESM2-0"
    )


def test_provenance_names_every_model_averaged(dirs):
    assert _make_source(*dirs, gcms=["MRI-ESM2-0", "MIROC6"]).provenance() == (
        "WorldClim 2.1 CMIP6 downscaled projections, mean of 2 models: MRI-ESM2-0, MIROC6"
    )
