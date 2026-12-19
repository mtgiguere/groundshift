from abc import ABC, abstractmethod

import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


class UnsupportedVariableError(KeyError):
    """A climate source does not provide a variable a crop profile asks for."""


class ClimateDataSource(ABC):
    @abstractmethod
    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        """Return a DataArray of values for the named variable over the region."""

    @abstractmethod
    def provenance(self) -> str:
        """Name the dataset and period (or models) behind every value fetched.

        Printed with every output, so a result can always be traced to the
        data that drove it.
        """
