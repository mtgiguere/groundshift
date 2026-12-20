"""on_grid: a layer put on the suitability score's cells before combining."""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.grid import on_grid


def _grid(values, y, x):
    return xr.DataArray(np.asarray(values, dtype=float), coords={"y": y, "x": x}, dims=("y", "x"))


def _score_grid(step, north=10.0, south=6.0, west=30.0, east=34.0):
    y = np.arange(north - step / 2, south, -step)
    x = np.arange(west + step / 2, east, step)
    return _grid(np.zeros((y.size, x.size)), y, x)


def test_a_coarser_layer_gives_each_cell_the_value_of_the_cell_it_sits_in():
    # 1° plugin layer, 1/6° (10′) score grid, as WorldClim's.
    coarse = _grid(
        [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]],
        y=[9.5, 8.5, 7.5, 6.5],
        x=[30.5, 31.5, 32.5, 33.5],
    )
    template = _score_grid(1 / 6)
    placed = on_grid(coarse, template)
    assert placed.shape == template.shape
    np.testing.assert_array_equal(placed.y.values, template.y.values)
    np.testing.assert_array_equal(placed.x.values, template.x.values)
    # 9.917 N, 30.083 E sits in the 1° cell centred at 9.5 N, 30.5 E.
    assert placed.isel(y=0, x=0).item() == pytest.approx(1.0)
    assert placed.isel(y=-1, x=-1).item() == pytest.approx(16.0)
    assert placed.sel(y=7.5833, x=32.25, method="nearest").item() == pytest.approx(11.0)


def test_a_finer_layer_is_averaged_into_each_cell():
    fine_y = np.arange(9.75, 6.0, -0.5)
    fine_x = np.arange(30.25, 34.0, 0.5)
    values = np.arange(fine_y.size * fine_x.size, dtype=float).reshape(fine_y.size, fine_x.size)
    placed = on_grid(_grid(values, fine_y, fine_x), _score_grid(1.0))
    assert placed.isel(y=0, x=0).item() == pytest.approx(values[:2, :2].mean())


def test_missing_source_cells_stay_missing():
    coarse = _grid([[np.nan, 2], [3, 4]], y=[9.0, 7.0], x=[31.0, 33.0])
    placed = on_grid(coarse, _score_grid(1.0))
    assert np.isnan(placed.isel(y=0, x=0).item())
    assert placed.isel(y=-1, x=-1).item() == pytest.approx(4.0)


def test_a_layer_already_on_the_grid_comes_back_as_it_is():
    template = _score_grid(1.0)
    layer = template + 0.5
    assert on_grid(layer, template) is layer


def test_the_result_takes_the_templates_coordinates_exactly():
    # Coordinates read from a file carry rounding; ones rebuilt from a grid's
    # origin and step differ in the last digits, and arithmetic between the
    # two then silently drops the cells that differ.
    template = _grid(
        np.zeros((4, 4)), y=[9.5, 8.5000000001, 7.5, 6.4999999999], x=[30.5, 31.5, 32.5, 33.5]
    )
    coarse = _grid(np.ones((2, 2)), y=[9.0, 7.0], x=[31.0, 33.0])
    placed = on_grid(coarse, template)
    np.testing.assert_array_equal(placed.y.values, template.y.values)
    assert (placed + template).shape == template.shape
