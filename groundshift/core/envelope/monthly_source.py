import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.monthly import BIOCLIM, MonthlyClimate, MonthlyClimateProvider
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange


class MonthlyClimateSource(ClimateDataSource):
    """Climate variables computed from any monthly provider.

    The provider decides where the numbers come from (dataset and period); the
    calculators decide how each variable is computed. Together they are an
    ordinary ClimateDataSource, so the envelope, plugins and phases need no
    change when either is swapped.

    The period is the provider's: time_range is accepted but not used.
    """

    def __init__(self, provider: MonthlyClimateProvider) -> None:
        self._provider = provider
        self._cached: tuple[tuple[float, float, float, float], MonthlyClimate] | None = None

    def provenance(self) -> str:
        definitions = "variables computed with WorldClim's bioclim definitions"
        return f"{self._provider.provenance()}; {definitions}"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable not in BIOCLIM:
            raise UnsupportedVariableError(f"'{variable}' — known variables: {sorted(BIOCLIM)}")
        return BIOCLIM[variable].compute(self._monthly(region))

    def _monthly(self, region: BoundingBox) -> MonthlyClimate:
        # A profile asks for several variables over one region; read the
        # 36 monthly grids once, not once per variable.
        key = (region.min_lon, region.min_lat, region.max_lon, region.max_lat)
        if self._cached is None or self._cached[0] != key:
            self._cached = (key, self._provider.monthly(region))
        return self._cached[1]
