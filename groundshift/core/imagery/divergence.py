"""Divergence: the climate score minus the vegetation a satellite sees, cell by cell.

Describe computes it from Sentinel-2 NDVI (--imagery sentinel2) and maps it; it
does not change the score, and zone confidence does not count it: with NDVI
rescaled to 0-1, bare ground reads about 0.5, so it is negative wherever a crop
scores low (core/opportunity/zone_confidence.py).
"""

import xarray as xr

from groundshift.core.grid import on_grid, require_same_grid
from groundshift.models.divergence_result import DivergenceResult
from groundshift.models.suitability_result import SuitabilityResult


def _normalize_ndvi(ndvi: xr.DataArray) -> xr.DataArray:
    # NDVI ∈ [−1, 1] → [0, 1] so it is directly comparable to suitability score.
    return (ndvi + 1.0) / 2.0


def compute_divergence(suitability: SuitabilityResult, ndvi: xr.DataArray) -> DivergenceResult:
    """Return the signed divergence between climate suitability and observed NDVI.

    Positive values: climate model predicts viability but satellite sees weak vegetation.
    Negative values: satellite sees strong vegetation the climate model underestimates.

    The NDVI is put on the score's cells first, each the area average of the NDVI
    cells it covers (core/grid.py): plain subtraction would keep only the
    coordinates both grids share and leave an empty or patchy surface.
    """
    normalized = _normalize_ndvi(on_grid(ndvi, suitability.score))
    require_same_grid(suitability.score, normalized, what="The score and the NDVI")
    surface = suitability.score - normalized
    return DivergenceResult(surface=surface)
