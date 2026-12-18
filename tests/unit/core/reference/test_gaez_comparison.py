import math

import numpy as np
import pytest
import xarray as xr

from groundshift.models.suitability_result import SuitabilityResult

# Groundshift grid: 1° cells, centres at lon 35.5, 36.5 and lat 9.5, 8.5
# (north-up, as rasterio reads it). Each cell spans [35, 36) × [9, 10) etc.
SCORE_X = [35.5, 36.5]
SCORE_Y = [9.5, 8.5]


def _suitability(values) -> SuitabilityResult:
    score = xr.DataArray(
        np.asarray(values, dtype="float64"),
        dims=["y", "x"],
        coords={"y": SCORE_Y, "x": SCORE_X},
    )
    return SuitabilityResult(score=score, confidence=xr.full_like(score, 0.8))


def _gaez(values, x, y) -> xr.DataArray:
    return xr.DataArray(
        np.asarray(values, dtype="float64"), dims=["y", "x"], coords={"y": y, "x": x}
    )


# GAEZ at half the cell size: 4 × 4 cells of 0.5° exactly covering the 2 × 2 score grid.
HALF_X = [35.25, 35.75, 36.25, 36.75]
HALF_Y = [9.75, 9.25, 8.75, 8.25]


def _compare(suitability, gaez):
    from groundshift.core.reference.gaez_comparison import compare_with_gaez

    return compare_with_gaez(suitability, gaez)


def test_no_overlap_gives_all_nan_surface_and_zero_cells():
    # GAEZ entirely outside the Groundshift grid: nothing to compare, but no crash.
    gaez = _gaez(np.full((2, 2), 0.5), x=[50.5, 51.5], y=[20.5, 19.5])
    result = _compare(_suitability(np.full((2, 2), 0.5)), gaez)
    assert np.isnan(result.surface.values).all()
    assert result.n_cells == 0
    assert math.isnan(result.mean_difference)
    assert math.isnan(result.mean_absolute_difference)
    assert math.isnan(result.correlation)


def test_identical_surfaces_on_the_same_grid_give_zero_difference():
    values = [[0.2, 0.4], [0.6, 0.8]]
    gaez = _gaez(values, x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability(values), gaez)
    np.testing.assert_allclose(result.surface.values, 0.0)
    assert result.n_cells == 4
    assert result.mean_difference == pytest.approx(0.0)
    assert result.mean_absolute_difference == pytest.approx(0.0)


def test_finer_gaez_cells_are_averaged_into_each_groundshift_cell():
    # The NW score cell [35, 36) × [9, 10) holds four GAEZ cells: 0.2, 0.4, 0.6, 0.8.
    # Their mean is 0.5, so with a Groundshift score of 0.9 the difference is 0.4.
    gaez_values = np.full((4, 4), 0.9)
    gaez_values[0:2, 0:2] = [[0.2, 0.4], [0.6, 0.8]]
    result = _compare(_suitability(np.full((2, 2), 0.9)), _gaez(gaez_values, HALF_X, HALF_Y))
    assert float(result.surface.sel(x=35.5, y=9.5)) == pytest.approx(0.4)
    assert float(result.surface.sel(x=36.5, y=8.5)) == pytest.approx(0.0)


def test_nan_gaez_cells_are_left_out_of_the_cell_average():
    # NW cell: three GAEZ cells at 0.3 and one NaN (e.g. a lake) → mean 0.3, not 0.225.
    gaez_values = np.full((4, 4), 0.5)
    gaez_values[0:2, 0:2] = [[0.3, 0.3], [0.3, np.nan]]
    result = _compare(_suitability(np.full((2, 2), 0.5)), _gaez(gaez_values, HALF_X, HALF_Y))
    assert float(result.surface.sel(x=35.5, y=9.5)) == pytest.approx(0.2)


def test_cell_with_only_nan_gaez_is_nan_and_not_counted():
    gaez_values = np.full((4, 4), 0.5)
    gaez_values[0:2, 0:2] = np.nan
    result = _compare(_suitability(np.full((2, 2), 0.5)), _gaez(gaez_values, HALF_X, HALF_Y))
    assert np.isnan(float(result.surface.sel(x=35.5, y=9.5)))
    assert result.n_cells == 3


def test_positive_difference_means_groundshift_is_more_optimistic_than_gaez():
    # surface = Groundshift score − GAEZ index (both 0–1).
    gaez = _gaez(np.full((2, 2), 0.3), x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability(np.full((2, 2), 0.7)), gaez)
    assert result.mean_difference == pytest.approx(0.4)


def test_mean_absolute_difference_does_not_let_opposite_errors_cancel():
    # Differences +0.2, −0.2, +0.2, −0.2: mean 0, mean absolute 0.2.
    gaez = _gaez([[0.3, 0.7], [0.3, 0.7]], x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability([[0.5, 0.5], [0.5, 0.5]]), gaez)
    assert result.mean_difference == pytest.approx(0.0)
    assert result.mean_absolute_difference == pytest.approx(0.2)


def test_correlation_is_one_when_gaez_ranks_cells_the_same_way():
    # The two indices measure different things (GAEZ: share of attainable yield;
    # Groundshift: climate-envelope fit), so their spatial pattern agreeing matters
    # more than their levels matching. A linear rescaling correlates perfectly.
    groundshift = [[0.2, 0.4], [0.6, 0.8]]
    gaez = _gaez([[0.1, 0.2], [0.3, 0.4]], x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability(groundshift), gaez)
    assert result.correlation == pytest.approx(1.0)


def test_correlation_is_nan_when_a_surface_is_constant():
    # Correlation is undefined with zero variance. NaN, not a crash or a fake 0.
    gaez = _gaez([[0.1, 0.2], [0.3, 0.4]], x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability(np.full((2, 2), 0.5)), gaez)
    assert math.isnan(result.correlation)


def test_nan_groundshift_cells_are_not_counted():
    gaez = _gaez(np.full((2, 2), 0.5), x=SCORE_X, y=SCORE_Y)
    result = _compare(_suitability([[np.nan, 0.5], [0.5, 0.5]]), gaez)
    assert result.n_cells == 3


def test_surface_keeps_the_groundshift_grid():
    result = _compare(
        _suitability(np.full((2, 2), 0.5)), _gaez(np.full((4, 4), 0.5), HALF_X, HALF_Y)
    )
    assert list(result.surface.dims) == ["y", "x"]
    np.testing.assert_allclose(result.surface.x.values, SCORE_X)
    np.testing.assert_allclose(result.surface.y.values, SCORE_Y)


def test_single_cell_wide_grid_raises_a_clear_error():
    # Cell edges come from the grid spacing, which one cell cannot give.
    # Fail loudly rather than guess a cell size.
    score = xr.DataArray([[0.5, 0.5]], dims=["y", "x"], coords={"y": [9.5], "x": SCORE_X})
    suitability = SuitabilityResult(score=score, confidence=xr.full_like(score, 0.8))
    with pytest.raises(ValueError, match="at least two cells"):
        _compare(suitability, _gaez(np.full((2, 2), 0.5), x=SCORE_X, y=SCORE_Y))
