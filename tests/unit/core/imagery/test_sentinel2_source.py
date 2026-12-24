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


def _write_tif(path: Path, fill_value: float) -> None:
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
def sentinel2_dir(tmp_path: Path) -> Path:
    _write_tif(tmp_path / "sentinel2_ndvi_ethiopia.tif", fill_value=0.72)
    return tmp_path


def _make_source(base_dir: Path):
    from groundshift.core.imagery.sentinel2_source import Sentinel2Source

    return Sentinel2Source(base_dir, "ethiopia")


def test_fetch_returns_dataarray(sentinel2_dir):
    source = _make_source(sentinel2_dir)
    result = source.fetch("ndvi", REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_fetch_clips_to_region(sentinel2_dir):
    source = _make_source(sentinel2_dir)
    result = source.fetch("ndvi", REGION, TIME_RANGE)
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


def test_fetch_preserves_fill_value(sentinel2_dir):
    source = _make_source(sentinel2_dir)
    result = source.fetch("ndvi", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.72, abs=1e-3)


def test_fetch_unknown_variable_raises_key_error(sentinel2_dir):
    source = _make_source(sentinel2_dir)
    with pytest.raises(KeyError, match="unknown_var"):
        source.fetch("unknown_var", REGION, TIME_RANGE)


def test_fetch_missing_file_raises_file_not_found_error(tmp_path):
    source = _make_source(tmp_path)  # empty dir — no files written
    with pytest.raises(FileNotFoundError):
        source.fetch("ndvi", REGION, TIME_RANGE)


def test_sentinel2_source_is_imagery_source(sentinel2_dir):
    from groundshift.core.imagery.imagery_source import ImagerySource
    from groundshift.core.imagery.sentinel2_source import Sentinel2Source

    assert issubclass(Sentinel2Source, ImagerySource)


def test_a_missing_file_says_how_to_get_it_and_ignores_another_regions(tmp_path):
    # A file from before December 2026, named for no region, is not read as
    # this region's: it may be any region's.
    _write_tif(tmp_path / "sentinel2_ndvi.tif", fill_value=0.5)
    with pytest.raises(FileNotFoundError) as raised:
        _make_source(tmp_path).fetch("ndvi", REGION, TIME_RANGE)
    message = str(raised.value)
    assert "sentinel2_ndvi_ethiopia.tif" in message
    assert "python scripts/ingest/download_sentinel2.py --region ethiopia" in message
    assert "sentinel2_ndvi.tif" in message
