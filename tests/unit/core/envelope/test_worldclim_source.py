from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
TIME_RANGE = TimeRange(start=datetime(2020, 1, 1), end=datetime(2021, 1, 1))
RESOLUTION = "10m"


def _write_tif(path: Path, fill_value: float) -> None:
    """Write a synthetic single-band GeoTIFF covering a superset of REGION."""
    transform = from_bounds(30.0, -5.0, 50.0, 20.0, 200, 250)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=250,
        width=200,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(np.full((1, 250, 200), fill_value, dtype="float32"))


@pytest.fixture
def worldclim_dir(tmp_path: Path) -> Path:
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_bio_1.tif", fill_value=21.0)
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_bio_12.tif", fill_value=2000.0)
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_elev.tif", fill_value=1200.0)
    return tmp_path


def _make_source(base_dir: Path):
    from groundshift.core.envelope.worldclim_source import WorldClimSource

    return WorldClimSource(base_dir, resolution=RESOLUTION)


def test_fetch_returns_dataarray(worldclim_dir):
    source = _make_source(worldclim_dir)
    result = source.fetch("mean_annual_temp_c", REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_fetch_clips_to_region(worldclim_dir):
    source = _make_source(worldclim_dir)
    result = source.fetch("mean_annual_temp_c", REGION, TIME_RANGE)
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


def test_fetch_preserves_fill_value_for_temp(worldclim_dir):
    source = _make_source(worldclim_dir)
    result = source.fetch("mean_annual_temp_c", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(21.0, abs=1e-3)


def test_fetch_preserves_fill_value_for_precip(worldclim_dir):
    source = _make_source(worldclim_dir)
    result = source.fetch("annual_precipitation_mm", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(2000.0, abs=1e-3)


def test_fetch_preserves_fill_value_for_elevation(worldclim_dir):
    source = _make_source(worldclim_dir)
    result = source.fetch("altitude_m", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1200.0, abs=1e-3)


def test_fetch_unknown_variable_raises_key_error(worldclim_dir):
    source = _make_source(worldclim_dir)
    with pytest.raises(KeyError, match="unknown_var"):
        source.fetch("unknown_var", REGION, TIME_RANGE)


def test_fetch_missing_file_raises_file_not_found_error(tmp_path):
    source = _make_source(tmp_path)  # empty dir — no files written
    with pytest.raises(FileNotFoundError, match="Run: python scripts/ingest/download_worldclim.py"):
        source.fetch("mean_annual_temp_c", REGION, TIME_RANGE)


def test_default_resolution_is_10m(worldclim_dir):
    from groundshift.core.envelope.worldclim_source import WorldClimSource

    source = WorldClimSource(worldclim_dir)
    result = source.fetch("mean_annual_temp_c", REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_warmest_quarter_temperature_is_bioclim_10(tmp_path):
    # Mean temperature of the warmest quarter: the growing-season temperature
    # for crops grown in one warm season, such as maize in a temperate climate.
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_bio_10.tif", fill_value=23.4)
    result = _make_source(tmp_path).fetch("warmest_quarter_temp_c", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(23.4)


def test_unknown_variable_raises_unsupported_variable_error(worldclim_dir):
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    with pytest.raises(UnsupportedVariableError):
        _make_source(worldclim_dir).fetch("unknown_var", REGION, TIME_RANGE)


def test_warmest_month_max_temperature_is_bioclim_5(tmp_path):
    # Mean daily maximum temperature of the warmest month: the heat a crop
    # meets in its hottest season, which an annual mean averages away.
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_bio_5.tif", fill_value=31.2)
    result = _make_source(tmp_path).fetch("warmest_month_max_temp_c", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(31.2)


def test_coldest_month_min_temperature_is_bioclim_6(tmp_path):
    _write_tif(tmp_path / f"wc2.1_{RESOLUTION}_bio_6.tif", fill_value=3.5)
    result = _make_source(tmp_path).fetch("coldest_month_min_temp_c", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(3.5)


def test_provenance_names_dataset_period_and_resolution(tmp_path):
    # Every output names the baseline that drove it. WorldClim 2.1's baseline
    # is the 1970-2000 average: decades older than "today".
    assert _make_source(tmp_path).provenance() == (
        "WorldClim 2.1 baseline climate, 1970-2000 average (10m)"
    )


# --- Elevation alone, for monthly baselines of any period


def _elevation(base_dir: Path):
    from groundshift.core.envelope.worldclim_source import WorldClimElevationSource

    return WorldClimElevationSource(base_dir)


def test_elevation_source_serves_altitude(worldclim_dir):
    result = _elevation(worldclim_dir).fetch("altitude_m", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1200.0)


def test_elevation_source_refuses_climate_variables(worldclim_dir):
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    with pytest.raises(UnsupportedVariableError):
        _elevation(worldclim_dir).fetch("mean_annual_temp_c", REGION, TIME_RANGE)


def test_elevation_source_provenance_names_no_climate_period(tmp_path):
    assert _elevation(tmp_path).provenance() == "WorldClim 2.1 elevation (10m)"


@pytest.mark.parametrize(
    "code, variable, dtype, nodata",
    [
        ("bio_1", "mean_annual_temp_c", "float32", -3.4e38),  # WorldClim's float fill
        ("elev", "altitude_m", "int16", -32768),  # WorldClim's elevation fill
    ],
)
def test_sea_and_missing_cells_come_back_missing_not_as_the_fill_value(
    tmp_path, code, variable, dtype, nodata
):
    # A fill value read as a number would score as a real place (0 for any
    # limit) and be counted among the scored cells.
    values = np.full((1, 250, 200), 100, dtype=dtype)
    values[0, :125, :] = nodata  # the northern half is sea
    with rasterio.open(
        tmp_path / f"wc2.1_{RESOLUTION}_{code}.tif",
        "w",
        driver="GTiff",
        height=250,
        width=200,
        count=1,
        dtype=dtype,
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, 200, 250),
        nodata=nodata,
    ) as dst:
        dst.write(values)
    result = _make_source(tmp_path).fetch(variable, REGION, TIME_RANGE).values
    assert np.isnan(result).any() and not np.isnan(result).all()
    assert np.nanmin(result) == 100
