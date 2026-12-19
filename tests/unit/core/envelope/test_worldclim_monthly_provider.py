"""WorldClim 2.1 monthly normals (1970-2000) as a monthly climate provider."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.models.bounding_box import BoundingBox

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)


def _write_tif(path: Path, value: float) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=150,
        width=120,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, 120, 150),
        nodata=-3.4e38,
    ) as dst:
        data = np.full((1, 150, 120), value, dtype="float32")
        data[0, 0, 0] = -3.4e38  # one fill cell, outside REGION
        dst.write(data)


@pytest.fixture
def normals_dir(tmp_path: Path) -> Path:
    for month in range(1, 13):
        _write_tif(tmp_path / f"wc2.1_10m_tmin_{month:02d}.tif", 10.0 + month)
        _write_tif(tmp_path / f"wc2.1_10m_tmax_{month:02d}.tif", 20.0 + month)
        _write_tif(tmp_path / f"wc2.1_10m_prec_{month:02d}.tif", 100.0)
    return tmp_path


def _provider(base_dir: Path):
    from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider

    return WorldClimNormalsProvider(base_dir)


def test_reads_twelve_months_of_each_variable_clipped_to_the_region(normals_dir):
    climate = _provider(normals_dir).monthly(REGION)
    assert climate.tmin.sizes["month"] == 12
    assert float(climate.tmax.isel(month=6).mean()) == pytest.approx(27.0)
    assert float(climate.prec.sum("month").mean()) == pytest.approx(1200.0)
    assert float(climate.tmin.x.min()) >= REGION.min_lon
    assert float(climate.tmin.x.max()) <= REGION.max_lon


def test_fill_values_become_missing(normals_dir):
    world = BoundingBox(min_lon=30.0, min_lat=-5.0, max_lon=50.0, max_lat=20.0)
    climate = _provider(normals_dir).monthly(world)
    assert int(np.isnan(climate.prec.isel(month=0).values).sum()) == 1


def test_missing_file_names_the_download_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_worldclim.py"):
        _provider(tmp_path).monthly(REGION)


def test_provenance_names_dataset_period_and_resolution(tmp_path):
    assert _provider(tmp_path).provenance() == (
        "WorldClim 2.1 monthly climate normals, 1970-2000 average (10m)"
    )


# --- A recent baseline built by download_worldclim_historical.py


def _historical(base_dir: Path, period: str = "1981-2000"):
    from groundshift.core.envelope.worldclim_monthly_provider import (
        WorldClimHistoricalProvider,
    )

    return WorldClimHistoricalProvider(base_dir, period)


def test_historical_reads_the_period_subdirectory(normals_dir, tmp_path):
    period_dir = tmp_path / "1981-2000"
    period_dir.mkdir()
    for f in normals_dir.glob("wc2.1_*.tif"):
        (period_dir / f.name).write_bytes(f.read_bytes())
    climate = _historical(tmp_path).monthly(REGION)
    assert float(climate.tmax.isel(month=0).mean()) == pytest.approx(21.0)


def test_historical_names_dataset_and_period(tmp_path):
    assert _historical(tmp_path, "2001-2020").provenance() == (
        "WorldClim 2.1 historical monthly weather (CRU-TS 4.06), 2001-2020 average (10m)"
    )


def test_historical_missing_period_names_the_script_and_period(tmp_path):
    expected = "download_worldclim_historical.py --period 2001-2020"
    with pytest.raises(FileNotFoundError, match=expected):
        _historical(tmp_path, "2001-2020").monthly(REGION)


def test_historical_refuses_a_malformed_period(tmp_path):
    with pytest.raises(ValueError, match="1960-2021"):
        _historical(tmp_path, "1950-1980")
