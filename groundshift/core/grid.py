"""One grid for everything combined cell by cell.

Plain xarray arithmetic keeps only the coordinates both operands share, so two
layers on different grids combine into an empty or patchy result without any
error. Every place that combines layers calls this first.
"""

import xarray as xr


def require_same_grid(*layers: object, what: str) -> None:
    """Raise ValueError unless every DataArray among `layers` has identical coordinates."""
    arrays = [layer for layer in layers if isinstance(layer, xr.DataArray)]
    try:
        xr.align(*arrays, join="exact")
    except ValueError as exc:
        raise ValueError(
            f"{what} must be on the same grid; their coordinates differ ({exc})"
        ) from exc
