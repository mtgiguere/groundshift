"""The result of the prescribe phase (core/phases/prescribe.py)."""

from dataclasses import dataclass

import xarray as xr


@dataclass
class ChangeProjection:
    """Projected score minus baseline score per cell, -1 to +1, for one scenario and
    horizon; NaN where either is missing."""

    scenario: str
    horizon_year: int
    delta: xr.DataArray


@dataclass
class PrescribeResult:
    """One change per projection, in predict's order."""

    change_projections: list[ChangeProjection]
