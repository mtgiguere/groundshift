"""CHIRPS monthly rain read onto the Landsat download's 0.1° cells."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from groundshift.core.imagery.chirps import SOURCE_TAG, chirps_path, monthly_rain


def _write(path, values, months, tags=None):
    bands, rows, cols = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=cols,
        height=rows,
        count=bands,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(38.0, 9.2, 0.05, 0.05),
    ) as ds:
        ds.write(values.astype("float32"))
        ds.descriptions = tuple(months)
        ds.update_tags(
            **({"source": SOURCE_TAG, "units": "mm per month"} if tags is None else tags)
        )


@pytest.fixture
def region_file(tmp_path):
    # Two months on 4 x 6 pixels of 0.05°: 2 x 3 cells of 0.1°.
    values = np.arange(2 * 4 * 6, dtype=float).reshape(2, 4, 6)
    values[0, 0, 0] = np.nan  # the sea, in one pixel of the first cell
    values[0, 2:4, 4:6] = np.nan  # a cell all sea
    _write(chirps_path("testland", tmp_path), values, ["2000-01", "2000-02"])
    return tmp_path, values


class TestMonthlyRain:
    def test_each_cell_is_the_mean_of_its_four_pixels(self, region_file):
        folder, values = region_file
        rain = monthly_rain("testland", folder)
        assert rain.dims == ("time", "y", "x")
        assert rain.shape == (2, 2, 3)
        assert float(rain[1, 0, 1]) == pytest.approx(values[1, 0:2, 2:4].mean())

    def test_the_cells_are_the_landsat_cells(self, region_file):
        rain = monthly_rain("testland", region_file[0])
        np.testing.assert_allclose(rain.y.values, [9.15, 9.05])
        np.testing.assert_allclose(rain.x.values, [38.05, 38.15, 38.25])

    def test_the_months_are_dates(self, region_file):
        rain = monthly_rain("testland", region_file[0])
        assert list(pd.DatetimeIndex(rain.time.values)) == [
            pd.Timestamp("2000-01-01"),
            pd.Timestamp("2000-02-01"),
        ]

    def test_a_cell_partly_at_sea_is_the_mean_of_its_land(self, region_file):
        folder, values = region_file
        rain = monthly_rain("testland", folder)
        assert float(rain[0, 0, 0]) == pytest.approx(np.nanmean(values[0, 0:2, 0:2]))

    def test_a_cell_all_at_sea_has_no_rain(self, region_file):
        rain = monthly_rain("testland", region_file[0])
        assert np.isnan(float(rain[0, 1, 2]))
        assert np.isfinite(float(rain[1, 1, 2]))

    def test_the_units_are_kept(self, region_file):
        assert monthly_rain("testland", region_file[0]).attrs["units"] == "mm per month"


class TestRefusals:
    def test_no_file_says_how_to_make_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="download_chirps.py --region testland"):
            monthly_rain("testland", tmp_path)

    def test_a_file_the_script_did_not_write_is_refused(self, tmp_path):
        _write(chirps_path("testland", tmp_path), np.ones((1, 2, 2)), ["2000-01"], tags={})
        with pytest.raises(ValueError, match="download_chirps.py"):
            monthly_rain("testland", tmp_path)
