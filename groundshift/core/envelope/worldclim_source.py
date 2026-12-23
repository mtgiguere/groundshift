"""WorldClim 2.1's published layers: bioclim variables and elevation, as GeoTIFFs.

WorldClimSource reads the ready-made 1970-2000 bioclim layers, against which
the monthly calculators are checked (monthly.py). WorldClimElevationSource
gives the WorldClim and manifest baselines and the projections their altitude.
"""

from pathlib import Path

import rioxarray  # noqa: F401 — registers the .rio accessor on xr.DataArray
import xarray as xr

from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Groundshift's names for WorldClim's file codes; bio_N is the "bio N" that
# BIOCLIM's calculators reproduce (monthly.py).
_VARIABLE_MAP: dict[str, str] = {
    "mean_annual_temp_c": "bio_1",
    "warmest_month_max_temp_c": "bio_5",
    "coldest_month_min_temp_c": "bio_6",
    "warmest_quarter_temp_c": "bio_10",
    "annual_precipitation_mm": "bio_12",
    "altitude_m": "elev",
}


class WorldClimSource(ClimateDataSource):
    """ClimateDataSource backed by WorldClim v2.1 GeoTIFF files.

    Files are expected at base_dir/wc2.1_{resolution}_{variable_code}.tif.
    time_range is accepted but ignored — WorldClim is a 1970-2000 climatological
    baseline, not a time series.
    """

    def __init__(self, base_dir: Path, resolution: str = "10m") -> None:
        self._base_dir = Path(base_dir)
        self._resolution = resolution

    def provenance(self) -> str:
        return f"WorldClim 2.1 baseline climate, 1970-2000 average ({self._resolution})"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable not in _VARIABLE_MAP:
            raise UnsupportedVariableError(
                f"'{variable}' — known variables: {sorted(_VARIABLE_MAP)}"
            )

        var_code = _VARIABLE_MAP[variable]
        path = self._base_dir / f"wc2.1_{self._resolution}_{var_code}.tif"

        if not path.exists():
            raise FileNotFoundError(
                f"WorldClim file not found: {path}\n"
                "Run: python scripts/ingest/download_worldclim.py"
            )

        with xr.open_dataarray(path, engine="rasterio") as src:
            return (
                src.squeeze("band", drop=True)
                .rio.clip_box(
                    minx=region.min_lon,
                    miny=region.min_lat,
                    maxx=region.max_lon,
                    maxy=region.max_lat,
                )
                .load()
            )


class WorldClimElevationSource(WorldClimSource):
    """WorldClim 2.1 elevation alone.

    Elevation does not change with the climate period, so a baseline of any
    period can take altitude from here. Climate variables are refused, so a
    1970-2000 value can never stand in for another period's.
    """

    def provenance(self) -> str:
        return f"WorldClim 2.1 elevation ({self._resolution})"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable != "altitude_m":
            raise UnsupportedVariableError(
                f"'{variable}' — WorldClim elevation serves altitude_m only"
            )
        return super().fetch(variable, region, time_range)
