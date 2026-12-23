"""A suitability score, as every phase produces it."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class SuitabilityResult:
    """A score, its confidence, and the plugins that changed it.

    score and confidence are grids of 0-1; score is NaN where a cell has no
    score (sea, or outside the data). plugins holds one line per plugin that
    ran, "name: data", so every output can say what its score rests on; empty
    when none ran.
    """

    score: xr.DataArray
    confidence: xr.DataArray
    plugins: tuple[str, ...] = ()
