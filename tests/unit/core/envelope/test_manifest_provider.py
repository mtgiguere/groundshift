"""An organisation's own monthly climate, described by a manifest.

The manifest names the dataset, its period and citation, where the 36 monthly
GeoTIFFs are and their units. Data on any grid or CRS is averaged onto the
grid of the WorldClim elevation it is paired with (10′ in the CLI), so
altitude, projections, GAEZ and anchors line up cell for cell.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.models.bounding_box import BoundingBox

# Template: 0.5° cells over 30-32°E, 0-2°N (4 × 4).
REGION = BoundingBox(min_lon=30.0, min_lat=0.0, max_lon=32.0, max_lat=2.0)
_BOUNDS = (30.0, 0.0, 32.0, 2.0)


def _write(path: Path, data: np.ndarray, bounds=_BOUNDS, crs=4326, nodata=None) -> None:
    height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=None if crs is None else CRS.from_epsg(crs),
        transform=from_bounds(*bounds, width, height),
        nodata=nodata,
    ) as dst:
        dst.write(data.astype("float32")[np.newaxis])


@pytest.fixture
def elevation(tmp_path: Path) -> WorldClimElevationSource:
    base = tmp_path / "worldclim"
    base.mkdir()
    _write(base / "wc2.1_10m_elev.tif", np.full((4, 4), 1500.0))
    return WorldClimElevationSource(base)


_MANIFEST = """\
dataset: Example national gridded climate v2
period: 1991-2020
citation: Example Met Agency (2024), doi:10.0000/example
files:
  tmin: tmin_{month}.tif
  tmax: tmax_{month}.tif
  prec: prec_{month}.tif
units:
  temperature: degC
  precipitation: mm/month
"""


def _org_data(folder: Path, tmin=12.0, tmax=26.0, prec=80.0, shape=(20, 20), **kw) -> None:
    for name, value in (("tmin", tmin), ("tmax", tmax), ("prec", prec)):
        for month in range(1, 13):
            data = value if isinstance(value, np.ndarray) else np.full(shape, value)
            _write(folder / f"{name}_{month:02d}.tif", data, **kw)


def _manifest(folder: Path, text: str = _MANIFEST) -> Path:
    path = folder / "manifest.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _provider(path, elevation):
    from groundshift.core.envelope.manifest_provider import ManifestProvider

    return ManifestProvider(path, grid=elevation)


@pytest.fixture
def org(tmp_path: Path) -> Path:
    folder = tmp_path / "org"
    folder.mkdir()
    return folder


# --- reading and regridding --------------------------------------------------


def test_reads_the_months_onto_the_elevation_grid(org, elevation):
    _org_data(org)
    climate = _provider(_manifest(org), elevation).monthly(REGION, None)
    template = elevation.fetch("altitude_m", REGION, None)
    assert climate.tmin.sizes["month"] == 12
    np.testing.assert_array_equal(climate.prec.x, template.x)
    np.testing.assert_array_equal(climate.prec.y, template.y)
    np.testing.assert_allclose(climate.tmax.values, 26.0)


def test_finer_data_is_averaged_into_each_cell(org, elevation):
    # 0.1° data: in the top-left 0.5° cell, 5 × 5 fine cells of which one
    # column (5 cells) is 100 mm and the rest 0 → the cell averages 20 mm.
    prec = np.zeros((20, 20))
    prec[0:5, 0] = 100.0
    _org_data(org, prec=prec)
    climate = _provider(_manifest(org), elevation).monthly(REGION, None)
    assert float(climate.prec.isel(month=0, y=0, x=0)) == pytest.approx(20.0)
    assert float(climate.prec.isel(month=0, y=0, x=1)) == pytest.approx(0.0)


def test_data_in_a_projected_crs_is_reprojected(org, elevation):
    # Web Mercator bounds a little wider than 30-32°E, 0-2°N.
    mercator = (3.33e6 - 2e4, -2e4, 3.562e6 + 2e4, 2.227e5 + 2e4)
    _org_data(org, tmin=10.0, tmax=20.0, prec=50.0, shape=(40, 40), bounds=mercator, crs=3857)
    climate = _provider(_manifest(org), elevation).monthly(REGION, None)
    np.testing.assert_allclose(climate.tmin.values, 10.0)
    np.testing.assert_array_equal(climate.tmin.x, elevation.fetch("altitude_m", REGION, None).x)


def test_nodata_is_left_out_of_the_average_and_uncovered_cells_are_missing(org, elevation):
    prec = np.full((20, 20), 60.0)
    prec[0:5, 0:5] = -9999.0  # the whole top-left cell is nodata
    prec[0:5, 5] = -9999.0  # one column of the next cell
    _org_data(org, prec=prec, nodata=-9999.0)
    climate = _provider(_manifest(org), elevation).monthly(REGION, None)
    assert np.isnan(float(climate.prec.isel(month=0, y=0, x=0)))
    assert float(climate.prec.isel(month=0, y=0, x=1)) == pytest.approx(60.0)


def test_data_that_does_not_cover_the_region_is_refused(org, elevation):
    _org_data(org, bounds=(100.0, 40.0, 102.0, 42.0))
    with pytest.raises(ValueError, match="does not cover"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_data_with_no_values_over_the_region_is_refused(org, elevation):
    # Its box covers the region, and every cell there is missing.
    _org_data(org, prec=np.full((20, 20), -9999.0), nodata=-9999.0)
    with pytest.raises(ValueError, match="prec_01.tif does not cover"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_data_that_does_not_say_where_it_is_is_refused(org, elevation):
    _org_data(org, crs=None)
    with pytest.raises(ValueError, match="no coordinate reference system"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_a_missing_file_names_the_file(org, elevation):
    _org_data(org)
    (org / "prec_07.tif").unlink()
    with pytest.raises(FileNotFoundError, match="prec_07.tif"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


# --- units ----------------------------------------------------------------------


def test_kelvin_is_converted_to_celsius(org, elevation):
    _org_data(org, tmin=285.15, tmax=299.15)
    text = _MANIFEST.replace("temperature: degC", "temperature: K")
    climate = _provider(_manifest(org, text), elevation).monthly(REGION, None)
    np.testing.assert_allclose(climate.tmin.values, 12.0, atol=1e-4)


def test_mm_per_day_becomes_the_monthly_total(org, elevation):
    _org_data(org, prec=2.0)
    text = _MANIFEST.replace("precipitation: mm/month", "precipitation: mm/day")
    climate = _provider(_manifest(org, text), elevation).monthly(REGION, None)
    assert float(climate.prec.isel(month=0).mean()) == pytest.approx(62.0)  # January
    assert float(climate.prec.isel(month=1).mean()) == pytest.approx(56.0)  # February


def test_kelvin_labelled_as_celsius_is_caught(org, elevation):
    _org_data(org, tmin=285.15, tmax=299.15)
    with pytest.raises(ValueError, match="Kelvin"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_temperatures_too_cold_to_be_real_are_caught(org, elevation):
    _org_data(org, tmin=-100.0)
    with pytest.raises(ValueError, match=r"tmin falls to -100\.0 °C.*check units.temperature"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_rain_too_heavy_to_be_real_is_caught(org, elevation):
    # Monthly totals labelled as daily: 200 mm a month becomes 200 mm every day.
    _org_data(org, prec=200.0)
    text = _MANIFEST.replace("mm/month", "mm/day")
    with pytest.raises(ValueError, match="6200 mm in a month.*check units.precipitation"):
        _provider(_manifest(org, text), elevation).monthly(REGION, None)


def test_swapped_minimum_and_maximum_are_caught(org, elevation):
    _org_data(org, tmin=26.0, tmax=12.0)
    with pytest.raises(ValueError, match="swapped"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


def test_negative_rainfall_is_caught(org, elevation):
    _org_data(org, prec=-5.0)
    with pytest.raises(ValueError, match="negative"):
        _provider(_manifest(org), elevation).monthly(REGION, None)


# --- the manifest -----------------------------------------------------------------


def test_provenance_names_the_dataset_period_citation_and_regridding(org, elevation):
    assert _provider(_manifest(org), elevation).provenance() == (
        "Example national gridded climate v2, 1991-2020 average "
        "(Example Met Agency (2024), doi:10.0000/example); "
        "averaged onto the grid of WorldClim 2.1 elevation (10m)"
    )


def test_period_is_read_from_the_manifest(org, elevation):
    assert _provider(_manifest(org), elevation).period == (1991, 2020)


@pytest.mark.parametrize("field", ["dataset", "period", "citation", "files", "units"])
def test_every_field_is_required(org, elevation, field):
    lines = [ln for ln in _MANIFEST.splitlines() if not ln.startswith(field)]
    if field in ("files", "units"):  # drop the nested lines too
        start = _MANIFEST.splitlines().index(f"{field}:")
        lines = _MANIFEST.splitlines()[:start] + _MANIFEST.splitlines()[start + 4 :]
        lines = [ln for ln in lines if ln.strip()]
    with pytest.raises(ValueError, match=field):
        _provider(_manifest(org, "\n".join(lines) + "\n"), elevation)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("temperature: degC", "temperature: F", "temperature"),
        ("precipitation: mm/month", "precipitation: inches", "precipitation"),
        ("period: 1991-2020", "period: recent", "period"),
        ("period: 1991-2020", "period: 2020-1991", "period"),
        ("tmin: tmin_{month}.tif", "tmin: tmin.tif", "{month}"),
    ],
)
def test_invalid_values_are_refused(org, elevation, old, new, message):
    with pytest.raises(ValueError, match=message.replace("{", r"\{").replace("}", r"\}")):
        _provider(_manifest(org, _MANIFEST.replace(old, new)), elevation)


def test_file_paths_are_relative_to_the_manifest(tmp_path, elevation):
    data = tmp_path / "org" / "grids"
    data.mkdir(parents=True)
    _org_data(data)
    text = _MANIFEST.replace("_{month}.tif", "_{month}.tif").replace(": tmin_", ": grids/tmin_")
    text = text.replace(": tmax_", ": grids/tmax_").replace(": prec_", ": grids/prec_")
    climate = _provider(_manifest(tmp_path / "org", text), elevation).monthly(REGION, None)
    np.testing.assert_allclose(climate.prec.values, 80.0)
