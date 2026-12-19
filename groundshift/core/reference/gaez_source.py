from pathlib import Path

import rioxarray
import xarray as xr

from groundshift.models.bounding_box import BoundingBox

# GAEZ v5 stores the suitability index as int16 in 0–10000.
_INDEX_MAX = 10000.0


class GaezDataNotFoundError(FileNotFoundError):
    """The GAEZ v5 file for the requested crop and settings is not on disk."""


class GaezSource:
    """FAO GAEZ v5 crop suitability index, read from FAO's own GeoTIFF files.

    Files keep FAO's bucket names, so ingest copies them unchanged:
    base_dir/GAEZ-V5.RES05-SXX.{period}.{climate}.{scenario}.{crop_code}.{management}.tif

    Each setting is one of GAEZ's file-name dimensions. The defaults pick the
    5 arc-minute, all-land-in-grid-cell index for the 1981–2000 AgERA5
    baseline at low input, rain-fed (LRLM): the smallholder setting. GAEZ v5
    publishes low-input layers for the historical baseline only; its future
    projections (FP2140 … FP8100, SSP126/370/585) are high input only.

    Values are rescaled to 0–1 and GAEZ nodata becomes NaN.
    """

    def __init__(
        self,
        base_dir: Path,
        *,
        period: str = "HP8100",
        climate: str = "AGERA5",
        scenario: str = "HIST",
        management: str = "LRLM",
    ) -> None:
        self._base_dir = Path(base_dir)
        self._prefix = f"GAEZ-V5.RES05-SXX.{period}.{climate}.{scenario}"
        self._management = management

    def filename(self, crop_code: str) -> str:
        """FAO's file name for this crop at this source's settings."""
        return f"{self._prefix}.{crop_code}.{self._management}.tif"

    def fetch(self, crop_code: str, region: BoundingBox) -> xr.DataArray:
        path = self._base_dir / self.filename(crop_code)
        if not path.exists():
            raise GaezDataNotFoundError(f"GAEZ v5 file not found: {path}")

        # masked=True turns the file's nodata (-9) into NaN before rescaling.
        with rioxarray.open_rasterio(path, masked=True) as src:
            clipped = src.squeeze("band", drop=True).rio.clip_box(
                minx=region.min_lon,
                miny=region.min_lat,
                maxx=region.max_lon,
                maxy=region.max_lat,
            )
            return (clipped / _INDEX_MAX).load()
