"""A climate source built from monthly climate: any provider, the run's calculators.

MonthlyClimateSource is how monthly data reaches the envelope: a baseline
(WorldClim's normals or historical periods, or an organisation's own data,
manifest_provider.py) or one CMIP6 model (worldclim_future_source.py). Its
months are read once per region and period and carry the run's ET0 when given
its method; each variable is computed by the run's calculators (calculators.py).
"""

import os
import threading

import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.et0 import REFERENCE_ET0, Et0Method
from groundshift.core.envelope.humidity import HELD_VARIABLES
from groundshift.core.envelope.monthly import (
    BIOCLIM,
    Calculator,
    MonthlyClimate,
    MonthlyClimateProvider,
)
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Variables that do not change with the climate period. Only these may come
# from the static source: anything else would mix periods silently.
STATIC_VARIABLES = frozenset({"altitude_m"})

# Season scores computed at once across a run's threads (a profile's seasons,
# climate_envelope.py; the climate models, worldclim_future_source.py). Each holds
# its daily grids while it runs: 230 MB for a maize season on Ethiopia's box. Measured
# on a maize projection there with 12 cores (December 23, 2026): 8 at once took 196 s,
# 5 took 227 s and 3 took 256 s, against 500 s one at a time; all 20 at once took
# 226 s and 6.3 GB (336 MB a season then), so more than 8 only crowd each other.
COMPUTE_AT_ONCE = min(8, os.cpu_count() or 1)
_computing = threading.BoundedSemaphore(COMPUTE_AT_ONCE)


def derived_definitions(calculators: dict[str, Calculator], only: list[str] | None = None) -> str:
    """'; name: definition' for each variable beyond bioclim, for provenance
    lines; with `only`, just the variables a result scored."""
    return "".join(
        f"; {name}: {calc.definition}"
        for name, calc in calculators.items()
        if name not in BIOCLIM and (only is None or name in only)
    )


class MonthlyClimateSource(ClimateDataSource):
    """Climate variables computed from any monthly provider.

    The provider decides where the numbers come from (dataset and period); the
    calculators decide how each variable is computed. Together they are an
    ordinary ClimateDataSource, so the envelope, plugins and phases need no
    change when either is swapped.

    time_range goes to the provider: baselines ignore it, projections take
    their scenario and period from it. Static variables (altitude) come from
    `static`, when given. Held variables (relative humidity,
    core/envelope/humidity.py) come from `held`, when given: one period's values
    serve every period, and the provenance says so.

    `calculators` are the run's definitions (calculators.load_calculators);
    without them only the bioclim variables are known, so a derived variable
    is never computed with a definition nobody chose. `et0` is the run's ET0
    method (core/envelope/et0.py): every climate read carries its ET0, and
    without it whatever needs ET0 is refused rather than given a method nobody chose.
    """

    def __init__(
        self,
        provider: MonthlyClimateProvider,
        static: ClimateDataSource | None = None,
        calculators: dict[str, Calculator] | None = None,
        held: ClimateDataSource | None = None,
        et0: Et0Method | None = None,
    ) -> None:
        self._provider = provider
        self._static = static
        self._held = held
        self._et0 = et0
        self._calculators = dict(BIOCLIM if calculators is None else calculators)
        self._cached: tuple[tuple, MonthlyClimate] | None = None
        # A profile's seasons ask from their own threads (climate_envelope.py).
        self._lock = threading.Lock()

    def provenance(self) -> str:
        return self._provenance(None)

    def provenance_for(self, variables: list[str]) -> str:
        return self._provenance(list(variables))

    def _provenance(self, only: list[str] | None) -> str:
        definitions = "variables computed with WorldClim's bioclim definitions"
        text = f"{self._provider.provenance()}; {definitions}"
        text += derived_definitions(self._calculators, only)
        if self._static is not None and (only is None or "altitude_m" in only):
            text += f"; altitude from {self._static.provenance()}"
        if self._held is not None and (only is None or set(only) & set(HELD_VARIABLES)):
            text += f"; {self._held.provenance()}"
        if self._et0 is not None and (only is None or REFERENCE_ET0 in only):
            text += f"; {self._et0.provenance()}"
        return text

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable in STATIC_VARIABLES and self._static is not None:
            return self._static.fetch(variable, region, time_range)
        if variable in HELD_VARIABLES and self._held is not None:
            return self._held.fetch(variable, region, time_range)
        if variable not in self._calculators:
            known = sorted(self._calculators)
            raise UnsupportedVariableError(f"'{variable}' — known variables: {known}")
        return self._calculators[variable].compute(self._monthly(region, time_range))

    def compute(
        self, calculator: Calculator, region: BoundingBox, time_range: TimeRange
    ) -> xr.DataArray:
        climate = self._monthly(region, time_range)
        with _computing:  # a season's daily grids: only so many at once
            return calculator.compute(climate)

    def _monthly(self, region: BoundingBox, time_range: TimeRange) -> MonthlyClimate:
        # A profile asks for several variables over one region and period;
        # read the 36 monthly grids (tmin, tmax, prec) once, not once per
        # variable. A different region, scenario or horizon is read again;
        # a baseline's period is fixed by its provider.
        key = (
            (region.min_lon, region.min_lat, region.max_lon, region.max_lat),
            time_range.scenario if time_range else None,
            time_range.horizon_year if time_range else None,
        )
        with self._lock:  # the first thread reads; the others wait for its months
            if self._cached is None or self._cached[0] != key:
                climate = self._provider.monthly(region, time_range)
                if self._et0 is not None:
                    climate = climate.with_et0(self._et0.monthly(climate, region))
                self._cached = (key, climate)
            return self._cached[1]
