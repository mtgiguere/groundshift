"""The interface of a satellite imagery source (Sentinel-2, Landsat)."""

from abc import ABC, abstractmethod

import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


class ImagerySource(ABC):
    """A satellite layer, by variable name, clipped to a region."""

    @abstractmethod
    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        """Return a DataArray of imagery values for the named variable over the region."""
