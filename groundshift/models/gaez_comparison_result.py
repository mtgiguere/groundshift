"""The comparison with one GAEZ v5 layer (core/reference/gaez_comparison.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class GaezComparisonResult:
    """Groundshift suitability compared with FAO GAEZ on the Groundshift grid.

    surface: Groundshift score − GAEZ index, per cell. Positive means Groundshift
        is more optimistic than GAEZ; negative, less. NaN where either is missing.
    n_cells: cells where both have a value; the statistics below use only these.
    mean_difference, mean_absolute_difference: the mean of the surface and of its
        absolute value over those cells. NaN when there are none.
    correlation: Pearson r across those cells. NaN when undefined (fewer than two
        cells, or either surface constant).
    """

    surface: xr.DataArray
    n_cells: int
    mean_difference: float
    mean_absolute_difference: float
    correlation: float
