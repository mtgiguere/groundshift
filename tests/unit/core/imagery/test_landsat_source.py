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
TIME_RANGE = TimeRange(start=datetime(1985, 1, 1), end=datetime(2024, 12, 31))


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
def landsat_dir(tmp_path: Path) -> Path:
    _write_tif(tmp_path / "landsat_ndvi_trend_ethiopia.tif", fill_value=-0.003)
    return tmp_path


def _make_source(base_dir: Path):
    from groundshift.core.imagery.landsat_source import LandsatSource

    return LandsatSource(base_dir, "ethiopia")


def test_fetch_returns_dataarray(landsat_dir):
    source = _make_source(landsat_dir)
    result = source.fetch("ndvi_trend", REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_fetch_clips_to_region(landsat_dir):
    source = _make_source(landsat_dir)
    result = source.fetch("ndvi_trend", REGION, TIME_RANGE)
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


def test_fetch_preserves_fill_value(landsat_dir):
    source = _make_source(landsat_dir)
    result = source.fetch("ndvi_trend", REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(-0.003, abs=1e-4)


def test_fetch_unknown_variable_raises_key_error(landsat_dir):
    source = _make_source(landsat_dir)
    with pytest.raises(KeyError, match="unknown_var"):
        source.fetch("unknown_var", REGION, TIME_RANGE)


def test_fetch_missing_file_raises_file_not_found_error(tmp_path):
    source = _make_source(tmp_path)
    with pytest.raises(FileNotFoundError):
        source.fetch("ndvi_trend", REGION, TIME_RANGE)


def test_landsat_source_is_imagery_source(landsat_dir):
    from groundshift.core.imagery.imagery_source import ImagerySource
    from groundshift.core.imagery.landsat_source import LandsatSource

    assert issubclass(LandsatSource, ImagerySource)


def test_a_missing_file_says_how_to_get_it_and_ignores_another_regions(tmp_path):
    # A file from before December 2026, named for no region, is not read as
    # this region's: it may be any region's.
    _write_tif(tmp_path / "landsat_ndvi_trend.tif", fill_value=0.5)
    with pytest.raises(FileNotFoundError) as raised:
        _make_source(tmp_path).fetch("ndvi_trend", REGION, TIME_RANGE)
    message = str(raised.value)
    assert "landsat_ndvi_trend_ethiopia.tif" in message
    assert "python scripts/ingest/download_landsat.py --region ethiopia" in message
    assert "landsat_ndvi_trend.tif" in message


def _write_years(path: Path) -> None:
    """A yearly file as scripts/ingest/download_landsat.py writes it: two corrections,
    three years, on 1-degree cells over 30-50 E, -5-20 N."""
    from scripts.ingest.download_landsat import _write_years as write

    y, x = np.arange(19.5, -5, -1.0), np.arange(30.5, 50, 1.0)
    stacks = {
        correction: xr.DataArray(
            np.stack([np.full((y.size, x.size), offset + 0.01 * n) for n in range(3)]),
            dims=("time", "y", "x"),
            coords={"time": [2000, 2001, 2002], "y": y, "x": x},
        )
        for correction, offset in (("region", 0.4), ("none", 0.3))
    }
    write(path, stacks, {"harmonize": "region"}, {"region": "fitted", "none": "as delivered"})


class TestTheYears:
    def test_each_years_ndvi_is_read_by_correction_and_year(self, tmp_path):
        _write_years(tmp_path / "landsat_ndvi_years_ethiopia.tif")
        years = _make_source(tmp_path).fetch("ndvi_years", REGION, TIME_RANGE)
        assert years.dims == ("correction", "year", "y", "x")
        assert list(years.correction.values) == ["region", "none"]
        assert list(years.year.values) == [2000, 2001, 2002]
        assert float(years.sel(correction="none", year=2002)[0, 0]) == pytest.approx(0.32)
        assert years.attrs["harmonize"] == "region"

    def test_the_years_are_clipped_to_the_region(self, tmp_path):
        _write_years(tmp_path / "landsat_ndvi_years_ethiopia.tif")
        years = _make_source(tmp_path).fetch("ndvi_years", REGION, TIME_RANGE)
        assert float(years.x.min()) >= REGION.min_lon - 1
        assert float(years.x.max()) <= REGION.max_lon + 1

    def test_without_the_file_it_says_how_to_make_it(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="download_landsat.py --region ethiopia"):
            _make_source(tmp_path).fetch("ndvi_years", REGION, TIME_RANGE)
