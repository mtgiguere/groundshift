"""
Tests for crop_area: where a crop is grown, put on the score grid so
calibration anchors are judged on the crop's own cells.

Synthetic rasters use Monfreda's layout: 5 arc-minute cells, y descending.
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.core.calibration.crop_area import (
    CropAreaDataNotFoundError,
    MonfredaSource,
    area_on_grid,
    census_label,
)
from groundshift.models.bounding_box import BoundingBox

_STEP = 1 / 12  # 5 arc-minutes


def _native(values, quality=None, lon0=10.0, lat0=2.0):
    """A 5′ grid whose top-left corner is (lon0, lat0), y descending."""
    values = np.asarray(values, dtype=float)
    ny, nx = values.shape
    x = lon0 + (np.arange(nx) + 0.5) * _STEP
    y = lat0 - (np.arange(ny) + 0.5) * _STEP
    ha = xr.DataArray(values, dims=("y", "x"), coords={"y": y, "x": x})
    q = np.full(values.shape, 1.0) if quality is None else np.asarray(quality, dtype=float)
    return ha, xr.DataArray(q, dims=("y", "x"), coords={"y": y, "x": x})


def _grid(nx, ny, step, lon0=10.0, lat0=2.0):
    x = lon0 + (np.arange(nx) + 0.5) * step
    y = lat0 - (np.arange(ny) + 0.5) * step
    return xr.DataArray(np.zeros((ny, nx)), dims=("y", "x"), coords={"y": y, "x": x})


class TestAreaOnGrid:
    def test_a_coarser_grid_sums_the_hectares_in_each_cell(self):
        # 10′ cells hold four 5′ cells each; hectares add up.
        ha, q = _native([[1, 2, 10, 20], [3, 4, 30, 40], [5, 5, 0, 0], [5, 5, 0, 0]])
        hectares, _ = area_on_grid(ha, q, _grid(2, 2, 2 * _STEP))
        np.testing.assert_allclose(hectares.values, [[10, 100], [20, 0]])

    def test_the_result_carries_the_score_grids_coordinates(self):
        ha, q = _native(np.ones((4, 4)))
        grid = _grid(2, 2, 2 * _STEP)
        hectares, quality = area_on_grid(ha, q, grid)
        np.testing.assert_allclose(hectares.x, grid.x)
        np.testing.assert_allclose(hectares.y, grid.y)
        np.testing.assert_allclose(quality.y, grid.y)

    def test_an_ascending_grid_is_filled_the_right_way_up(self):
        ha, q = _native([[1, 1], [9, 9]])  # north row 1s, south row 9s
        grid = _grid(2, 2, _STEP).sortby("y")  # south first
        hectares, _ = area_on_grid(ha, q, grid)
        np.testing.assert_allclose(hectares.values[:, 0], [9, 1])

    def test_quality_is_the_area_weighted_census_quality(self):
        # 100 ha at county level (1.0) and 300 ha at national level (0.25).
        values = np.zeros((4, 4))
        values[0, :2] = [100, 300]
        quality = np.full((4, 4), 0.5)
        quality[0, :2] = [1.0, 0.25]
        ha, q = _native(values, quality=quality)
        _, on_grid = area_on_grid(ha, q, _grid(2, 2, 2 * _STEP))
        assert float(on_grid.values[0, 0]) == pytest.approx((100 * 1.0 + 300 * 0.25) / 400)

    def test_quality_is_nan_where_no_crop_is_grown(self):
        ha, q = _native(np.zeros((4, 4)))
        _, quality = area_on_grid(ha, q, _grid(2, 2, 2 * _STEP))
        assert np.isnan(quality.values).all()

    def test_a_finer_grid_takes_its_share_of_the_cell_it_sits_in(self):
        # A 2.5′ grid cell is a quarter of a 5′ cell: a quarter of its hectares.
        ha, q = _native([[400.0, 0.0], [0.0, 0.0]], quality=[[0.75, 1.0], [1.0, 1.0]])
        hectares, quality = area_on_grid(ha, q, _grid(2, 2, _STEP / 2))  # top-left cell
        np.testing.assert_allclose(hectares.values, np.full((2, 2), 100.0))
        np.testing.assert_allclose(quality.values, np.full((2, 2), 0.75))

    def test_a_grid_finer_one_way_and_coarser_the_other_is_refused(self):
        ha, q = _native(np.ones((4, 4)))
        grid = _grid(2, 2, _STEP)
        grid = grid.assign_coords(x=grid.x.values[0] + np.array([0, 0.5 * _STEP]))
        grid = grid.assign_coords(y=grid.y.values[0] - np.array([0, 2 * _STEP]))
        with pytest.raises(ValueError, match="finer than the crop map on one axis"):
            area_on_grid(ha, q, grid)

    def test_a_grid_of_one_cell_on_an_axis_is_refused(self):
        ha, q = _native(np.ones((2, 2)))
        with pytest.raises(ValueError, match="at least two cells"):
            area_on_grid(ha, q, _grid(1, 1, _STEP))


class TestCensusLabel:
    @pytest.mark.parametrize(
        "quality, label",
        [
            (1.0, "county"),
            (0.9, "county"),
            (0.75, "state or province"),
            (0.55, "interpolated from nearby census"),
            (0.25, "national"),
            (0.05, "missing"),
        ],
    )
    def test_names_the_nearest_census_level(self, quality, label):
        assert census_label(quality) == label


def _write_tif(path: Path, values: np.ndarray, bounds=(10.0, 0.0, 10.5, 0.5)) -> None:
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(*bounds, width, height),
    ) as dst:
        dst.write(values.astype("float32")[np.newaxis, :, :])


_BOX = BoundingBox(min_lon=10.0, min_lat=0.0, max_lon=10.5, max_lat=0.5)


class TestMonfredaSource:
    def test_file_names_are_monfredas_own(self):
        assert MonfredaSource(Path(".")).filenames("grape") == (
            "grape_HarvestedAreaHectares.tif",
            "grape_DataQuality_HarvestedArea.tif",
        )

    def test_reads_hectares_and_census_quality(self, tmp_path):
        _write_tif(tmp_path / "olive_HarvestedAreaHectares.tif", np.full((6, 6), 12.0))
        _write_tif(tmp_path / "olive_DataQuality_HarvestedArea.tif", np.full((6, 6), 0.75))
        hectares, quality = MonfredaSource(tmp_path).fetch("olive", _BOX)
        assert float(hectares.sum()) == pytest.approx(36 * 12.0)
        assert float(quality.mean()) == pytest.approx(0.75)

    def test_missing_and_negative_values_count_as_no_crop(self, tmp_path):
        values = np.full((6, 6), 5.0)
        values[0, 0], values[0, 1] = np.nan, -1.0
        _write_tif(tmp_path / "olive_HarvestedAreaHectares.tif", values)
        _write_tif(tmp_path / "olive_DataQuality_HarvestedArea.tif", np.full((6, 6), 1.0))
        hectares, _ = MonfredaSource(tmp_path).fetch("olive", _BOX)
        assert float(hectares.sum()) == pytest.approx(34 * 5.0)

    def test_a_missing_file_says_which_and_how_to_get_it(self, tmp_path):
        with pytest.raises(CropAreaDataNotFoundError, match="download_monfreda"):
            MonfredaSource(tmp_path).fetch("olive", _BOX)

    def test_on_grid_gives_the_crop_area_on_the_score_grid(self, tmp_path):
        _write_tif(tmp_path / "olive_HarvestedAreaHectares.tif", np.full((6, 6), 10.0))
        _write_tif(tmp_path / "olive_DataQuality_HarvestedArea.tif", np.full((6, 6), 1.0))
        grid = _grid(3, 3, 2 * _STEP, lon0=10.0, lat0=0.5)
        area = MonfredaSource(tmp_path).on_grid("olive", grid)
        assert area.crop == "olive"
        np.testing.assert_allclose(area.hectares.values, np.full((3, 3), 40.0))
        assert area.source == MonfredaSource(tmp_path).provenance()

    def test_provenance_names_the_dataset_period_and_what_it_counts(self):
        text = MonfredaSource(Path(".")).provenance()
        assert "Monfreda" in text and "2008" in text
        assert "1997-2003" in text
        assert "irrigated and rain-fed together" in text
