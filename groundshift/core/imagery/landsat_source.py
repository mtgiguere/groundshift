"""The Landsat NDVI trend, for describe's --imagery landsat."""

from pathlib import Path

import rioxarray  # noqa: F401 — registers the .rio accessor on xr.DataArray
import xarray as xr

from groundshift.core.imagery.imagery_source import ImagerySource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Each file names its region, as scripts/ingest/download_landsat.py writes it.
_VARIABLE_MAP: dict[str, str] = {
    "ndvi_trend": "landsat_ndvi_trend_{region}.tif",
}


class LandsatSource(ImagerySource):
    """ImagerySource backed by a pre-computed Landsat NDVI trend GeoTIFF.

    The trend surface (NDVI/year slope from OLS regression over the full
    archive) is produced by scripts/ingest/download_landsat.py. Negative
    values indicate multi-decade decline; positive indicate improvement.

    The file read is base_dir/landsat_ndvi_trend_{region_id}.tif, the name the
    script writes for that region. time_range is accepted but not used: the
    trend covers the whole archive. Raises KeyError for any variable but
    "ndvi_trend", and FileNotFoundError without the region's file.
    """

    def __init__(self, base_dir: Path, region_id: str) -> None:
        self._base_dir = Path(base_dir)
        self._region_id = region_id

    def path(self, variable: str) -> Path:
        """The file a variable is read from, for this source's region."""
        if variable not in _VARIABLE_MAP:
            raise KeyError(f"'{variable}' — known variables: {sorted(_VARIABLE_MAP)}")
        return self._base_dir / _VARIABLE_MAP[variable].format(region=self._region_id)

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        path = self.path(variable)
        if not path.exists():
            raise FileNotFoundError(
                f"Landsat file not found: {path}. Run python scripts/ingest/download_landsat.py "
                f"--region {self._region_id}. A landsat_ndvi_trend.tif from before December "
                "2026 names no region, so it is not read for this one."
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
