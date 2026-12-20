from dataclasses import dataclass

import xarray as xr


@dataclass
class SuitabilityResult:
    """A score, its confidence, and the plugins that changed it.

    plugins holds one line per plugin that ran, "name: data", so every
    output can say what its score rests on; empty when none ran.
    """

    score: xr.DataArray
    confidence: xr.DataArray
    plugins: tuple[str, ...] = ()
