"""Where climate variables come from: the interface every climate source meets.

The envelope (climate_envelope.py), plugins and phases ask a ClimateDataSource
for variables by name and never see the dataset behind it, so a baseline, a
projection or an organisation's own data can be swapped without other change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import xarray as xr

from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

if TYPE_CHECKING:
    from groundshift.core.envelope.monthly import Calculator


class UnsupportedVariableError(KeyError):
    """A climate source does not provide a variable a crop profile asks for."""


class ClimateDataSource(ABC):
    """Climate variable grids for a region and period, and the data they came from.

    Variables are named with their unit (yaml_loader.py): mean_annual_temp_c in
    °C, annual_precipitation_mm in mm, altitude_m in metres.
    """

    @abstractmethod
    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        """Return a DataArray of values for the named variable over the region.

        Clipped to the region, with y/x dimensions; NaN where the source has no
        value. Raises UnsupportedVariableError for a variable it does not provide.
        """

    @abstractmethod
    def provenance(self) -> str:
        """Name the dataset and period (or models) behind every value fetched.

        Printed with every output, so a result can always be traced to the
        data that drove it.
        """

    def provenance_for(self, variables: list[str]) -> str:
        """Provenance naming only what these variables need. Sources that
        define variables themselves (monthly calculators) narrow it; others
        give their full provenance."""
        return self.provenance()

    def compute(
        self, calculator: Calculator, region: BoundingBox, time_range: TimeRange
    ) -> xr.DataArray:
        """Run a crop's own calculator (e.g. Ecocrop's planting window) over this
        source's monthly climate. Sources without months cannot: they raise
        UnsupportedVariableError."""
        raise UnsupportedVariableError(
            f"{self.provenance()} has no monthly climate, so it cannot compute "
            f"'{calculator.definition}'"
        )
