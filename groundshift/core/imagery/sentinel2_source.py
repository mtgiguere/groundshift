"""Sentinel-2 NDVI, for describe's --imagery sentinel2."""

from pathlib import Path

import rioxarray  # noqa: F401 — registers the .rio accessor on xr.DataArray
import xarray as xr

from groundshift.core.imagery.imagery_source import ImagerySource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# Each file names its region, as scripts/ingest/download_sentinel2.py writes it.
_VARIABLE_MAP: dict[str, str] = {
    "ndvi": "sentinel2_ndvi_{region}.tif",
}


class Sentinel2Source(ImagerySource):
    """ImagerySource backed by pre-computed Sentinel-2 GeoTIFF files.

    The file read is base_dir/sentinel2_ndvi_{region_id}.tif, the name
    scripts/ingest/download_sentinel2.py writes for that region; the only
    variable is "ndvi".
    time_range is accepted but currently ignored — files represent a
    composited or single-date mosaic, not a time series. Raises KeyError for
    another variable and FileNotFoundError without the region's file.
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
                f"Sentinel-2 file not found: {path}. Run python "
                f"scripts/ingest/download_sentinel2.py --region {self._region_id}. A "
                "sentinel2_ndvi.tif from before December 2026 names no region, so it is not "
                "read for this one."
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
