"""Compare Groundshift suitability with FAO GAEZ as an independent reference.

GAEZ is used here only as a benchmark, never as an input to the score. If GAEZ
is ever added as a scoring plugin, the score passed to compare_with_gaez must be
computed without that plugin; otherwise the comparison partly measures GAEZ
against itself.
"""

import numpy as np
import xarray as xr

from groundshift.models.gaez_comparison_result import GaezComparisonResult
from groundshift.models.suitability_result import SuitabilityResult


def _cell_index(gaez_coords: np.ndarray, score_coords: np.ndarray) -> np.ndarray:
    # Index of the score cell that contains each GAEZ cell centre, from the
    # score grid's regular spacing. Works for ascending or descending axes.
    if score_coords.size < 2:
        raise ValueError(
            "The Groundshift grid needs at least two cells along each axis "
            "to work out its cell size."
        )
    step = score_coords[1] - score_coords[0]
    first_edge = score_coords[0] - step / 2
    return np.floor((gaez_coords - first_edge) / step).astype(int)


def _aggregate_to_grid(gaez: xr.DataArray, score: xr.DataArray) -> xr.DataArray:
    """Area-average the finer GAEZ cells into each Groundshift cell.

    Averaging, not interpolating, keeps every value a real GAEZ value. NaN GAEZ
    cells are left out of a cell's average; a cell with none left is NaN.
    """
    ny, nx = score.sizes["y"], score.sizes["x"]
    iy = _cell_index(gaez.y.values, score.y.values)
    ix = _cell_index(gaez.x.values, score.x.values)
    iy2, ix2 = np.meshgrid(iy, ix, indexing="ij")
    values = gaez.transpose("y", "x").values

    keep = (iy2 >= 0) & (iy2 < ny) & (ix2 >= 0) & (ix2 < nx) & ~np.isnan(values)
    sums = np.zeros((ny, nx))
    counts = np.zeros((ny, nx))
    np.add.at(sums, (iy2[keep], ix2[keep]), values[keep])
    np.add.at(counts, (iy2[keep], ix2[keep]), 1)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / counts, np.nan)
    return xr.DataArray(mean, dims=["y", "x"], coords={"y": score.y, "x": score.x})


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compare_with_gaez(suitability: SuitabilityResult, gaez: xr.DataArray) -> GaezComparisonResult:
    """Return Groundshift score − GAEZ index on the Groundshift grid, with summary stats.

    Both inputs are 0–1. They measure different things (Groundshift: climate
    envelope fit; GAEZ: share of attainable yield), so the correlation, which
    asks whether they rank places the same way, is the main agreement measure;
    the differences show where and in which direction they part ways.

    Describe calls it once per GAEZ v5 layer: the suitability index and the
    climate-only fc0 (core/phases/describe.py).
    """
    score = suitability.score.transpose("y", "x")
    gaez_on_grid = _aggregate_to_grid(gaez, score)
    surface = score - gaez_on_grid

    both = ~np.isnan(surface.values)
    if not both.any():
        nan = float("nan")
        return GaezComparisonResult(surface, 0, nan, nan, nan)

    diffs = surface.values[both]
    return GaezComparisonResult(
        surface=surface,
        n_cells=int(both.sum()),
        mean_difference=float(diffs.mean()),
        mean_absolute_difference=float(np.abs(diffs).mean()),
        correlation=_correlation(score.values[both], gaez_on_grid.values[both]),
    )
