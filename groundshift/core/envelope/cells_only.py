"""A climate source whose calculators see only some cells of its grid.

Every other cell's months (and every fetched value there) are missing. The
engine scores each cell on its own months, and a season skips a cell with a
missing month (gaez_profile.py, perennial.py, winter.py), so a kept cell scores
exactly as it does on the whole grid and the cells left out cost almost nothing.

Prescribe uses it to score other crops only where the crop is losing
(core/opportunity/alternatives.py): there a GAEZ season's daily crop water
balance, run for every cell and calendar, is most of a run's time.
"""

from __future__ import annotations

from dataclasses import replace

import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate
from groundshift.core.grid import require_same_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


class CellsOnlySource(ClimateDataSource):
    """`source` with every cell outside `cells` (True to keep, on the source's grid)
    missing. Raises ValueError when the source's grid is not the cells' grid."""

    def __init__(self, source: ClimateDataSource, cells: xr.DataArray) -> None:
        self._source = source
        self._cells = cells.astype(bool)

    def _kept(self, layer: xr.DataArray) -> xr.DataArray:
        grid = layer.isel(month=0, drop=True) if "month" in layer.dims else layer
        require_same_grid(grid, self._cells, what="A climate grid and the cells kept")
        return layer.where(self._cells)

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        return self._kept(self._source.fetch(variable, region, time_range))

    def provenance(self) -> str:
        return self._source.provenance()

    def provenance_for(self, variables: list[str]) -> str:
        return self._source.provenance_for(variables)

    def compute(
        self, calculator: Calculator, region: BoundingBox, time_range: TimeRange
    ) -> xr.DataArray:
        def on_kept_cells(climate: MonthlyClimate) -> xr.DataArray:
            kept = replace(
                climate,
                tmin=self._kept(climate.tmin),
                tmax=self._kept(climate.tmax),
                prec=self._kept(climate.prec),
                et0=None if climate.et0 is None else self._kept(climate.et0),
            )
            return calculator.compute(kept)

        masked = Calculator(on_kept_cells, calculator.definition, calculator.caveat)
        return self._source.compute(masked, region, time_range)
