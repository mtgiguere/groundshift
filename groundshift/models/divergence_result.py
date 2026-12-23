"""The imagery divergence (core/imagery/divergence.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class DivergenceResult:
    """Climate score minus Sentinel-2 NDVI rescaled to 0-1, per cell, -1 to +1.

    Above 0, the climate scores higher than the vegetation seen.
    """

    surface: xr.DataArray
