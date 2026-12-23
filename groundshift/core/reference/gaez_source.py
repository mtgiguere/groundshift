"""FAO GAEZ v5 layers, read from FAO's own GeoTIFFs, for comparison only (--gaez)."""

from pathlib import Path

import rioxarray
import xarray as xr

from groundshift.models.bounding_box import BoundingBox

# GAEZ v5 stores the suitability index and the constraint factors in 0–10000.
_INDEX_MAX = 10000.0

# The two GAEZ v5 layers Groundshift compares against (GAEZ v4 Model
# Documentation, Tables 4-2 and 7-4, for the map types):
# - the suitability index, "average suitability index of total grid cell"
#   (Module V): climate, then soil and terrain, over all land in the cell;
# - fc0, the "combined temperature, soil moisture and agro-climatic constraint
#   factor" (Module II/III): climate alone, which is what Groundshift models.
SUITABILITY = "RES05-SXX"
CLIMATE_ONLY = "RES02-FC0"


class GaezDataNotFoundError(FileNotFoundError):
    """The GAEZ v5 file for the requested crop and settings is not on disk."""


class GaezSource:
    """An FAO GAEZ v5 crop layer, read from FAO's own GeoTIFF files.

    Files keep FAO's bucket names, so ingest copies them unchanged:
    base_dir/GAEZ-V5.{mapset}.{period}.{climate}.{scenario}.{crop_code}.{management}.tif

    The mapset is the suitability index (SUITABILITY, the default; 3-letter crop
    codes) or the climate-only constraint factor (CLIMATE_ONLY; 4-letter codes).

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
        mapset: str = SUITABILITY,
        period: str = "HP8100",
        climate: str = "AGERA5",
        scenario: str = "HIST",
        management: str = "LRLM",
    ) -> None:
        self._base_dir = Path(base_dir)
        self._prefix = f"GAEZ-V5.{mapset}.{period}.{climate}.{scenario}"
        self._management = management

    def filename(self, crop_code: str) -> str:
        """FAO's file name for this crop at this source's settings."""
        return f"{self._prefix}.{crop_code}.{self._management}.tif"

    def fetch(self, crop_code: str, region: BoundingBox) -> xr.DataArray:
        """The layer clipped to region, 0–1, NaN where GAEZ has no data.

        Raises GaezDataNotFoundError without the file.
        """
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
