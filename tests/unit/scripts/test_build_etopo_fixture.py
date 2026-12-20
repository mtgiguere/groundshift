"""The offline elevation fixture's pure helpers (scripts/fixtures/build_etopo_fixture.py).

The download itself (I/O boundary) is not tested here.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from scripts.fixtures.build_etopo_fixture import cell_means, subset_url

FIXTURES = Path(__file__).parents[2] / "fixtures"


def _nodes(values: np.ndarray, lat0: float = 7.0, lon0: float = 38.5) -> xr.DataArray:
    """ETOPO1-like nodes every 1′ from (lat0, lon0)."""
    ny, nx = values.shape
    return xr.DataArray(
        values.astype("float64"),
        dims=("latitude", "longitude"),
        coords={"latitude": lat0 + np.arange(ny) / 60, "longitude": lon0 + np.arange(nx) / 60},
    )


class TestSubsetUrl:
    def test_asks_noaas_erddap_for_etopo1_over_https(self):
        url = subset_url((38.5, 7.0, 40.0, 8.5))
        assert url == (
            "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?"
            "altitude%5B(7.0):1:(8.5)%5D%5B(38.5):1:(40.0)%5D"
        )


class TestCellMeans:
    def test_each_half_degree_cell_is_the_mean_of_its_1_minute_nodes(self):
        # Two cells side by side: 30 nodes each way per cell, plus the shared edge.
        values = np.full((31, 61), 100.0)
        values[:, 30:] = 300.0
        means = cell_means(_nodes(values), y=np.array([7.25]), x=np.array([38.75, 39.25]))
        np.testing.assert_allclose(means, [[100.0, 300.0]])

    def test_a_node_on_the_edge_belongs_to_the_cell_above_it(self):
        # [lower, upper): the node at 7.5 °N starts the next cell.
        values = np.full((61, 31), 100.0)
        values[30, :] = 1000.0
        means = cell_means(_nodes(values), y=np.array([7.25, 7.75]), x=np.array([38.75]))
        assert means[0, 0] == pytest.approx(100.0)
        assert means[1, 0] == pytest.approx((1000.0 + 29 * 100.0) / 30)

    def test_the_ocean_floor_is_left_out(self):
        # ETOPO1 holds bathymetry too: a coastal cell is the mean of its land.
        values = np.full((31, 31), 200.0)
        values[:, :15] = -3000.0
        means = cell_means(_nodes(values), y=np.array([7.25]), x=np.array([38.75]))
        assert means[0, 0] == pytest.approx(200.0)

    def test_a_cell_with_no_land_has_no_value(self):
        values = np.full((31, 31), -50.0)
        means = cell_means(_nodes(values), y=np.array([7.25]), x=np.array([38.75]))
        assert np.isnan(means[0, 0])


def test_every_climate_fixture_has_altitude_on_its_grid():
    for climate_file in sorted((FIXTURES / "cruts").glob("*.nc")):
        with (
            xr.open_dataset(climate_file) as climate,
            xr.open_dataset(FIXTURES / "etopo" / climate_file.name) as elevation,
        ):
            np.testing.assert_array_equal(elevation["y"].values, climate["y"].values)
            np.testing.assert_array_equal(elevation["x"].values, climate["x"].values)
            land = np.isfinite(climate["tmin"].isel(month=0).values)
            assert np.isfinite(elevation["altitude_m"].values[land]).all(), climate_file.stem
