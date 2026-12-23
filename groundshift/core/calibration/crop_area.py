"""Where a crop is grown, put on the score grid.

Calibration anchors are judged on the crop's own cells: a box drawn around a
growing region also takes in mountains, deserts and forest where the crop is
not grown. The default map is Monfreda, Ramankutty & Foley (2008), which
spreads census statistics over a cropland map without any crop suitability
model, so anchors are not graded against another model's opinion. (SPAM 2010
was considered and set aside: its allocation is capped by GAEZ v3.0's suitable
area, Yu et al. 2020, ESSD 12:3545, Eq. 5.)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rioxarray
import xarray as xr

from groundshift.models.bounding_box import BoundingBox

# Monfreda's census-quality categories (metadata, June 2018): 1 county-level
# census, 0.75 state-level, 0.5 interpolated with census data from within 2
# degrees, 0.25 country-level, 0 missing. Below 0.5 the map has only national
# statistics, spread over cropland: it cannot say where in a country the crop
# grows, so an anchor there is judged on its whole box.
SUBNATIONAL_QUALITY = 0.5

_CENSUS_LEVELS = {
    1.0: "county",
    0.75: "state or province",
    0.5: "interpolated from nearby census",
    0.25: "national",
    0.0: "missing",
}


class CropAreaDataNotFoundError(FileNotFoundError):
    """The crop map file for the requested crop is not on disk."""


@dataclass(frozen=True)
class CropArea:
    """Harvested area of one crop and its census quality, on a score grid."""

    crop: str
    hectares: xr.DataArray
    quality: xr.DataArray  # area-weighted census quality; NaN where no crop
    source: str


def census_label(quality: float) -> str:
    """The census level nearest to an area-weighted quality."""
    nearest = min(_CENSUS_LEVELS, key=lambda level: abs(level - quality))
    return _CENSUS_LEVELS[nearest]


def _step(coord: xr.DataArray, what: str) -> float:
    if coord.size < 2:
        raise ValueError(f"{what} needs at least two cells on each axis to know its cell size")
    return float(abs(coord.values[1] - coord.values[0]))


def area_on_grid(
    hectares: xr.DataArray, quality: xr.DataArray, grid: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Hectares and area-weighted census quality on the cells of `grid`.

    A coarser grid sums the crop map's cells whose centres fall in each of its
    cells. A finer grid takes, in each cell, its share of the crop-map cell it
    sits in. Hectares are a total per cell, not a density, hence a sum and a
    share rather than an average. Quality is NaN where a cell has no crop.
    Raises ValueError when the grid is finer than the map on one axis and
    coarser on the other.
    """
    dx, dy = _step(grid.x, "the score grid"), _step(grid.y, "the score grid")
    sx, sy = _step(hectares.x, "the crop map"), _step(hectares.y, "the crop map")
    coords = {"y": grid.y, "x": grid.x}
    # Tolerance for floating-point degrees: equal cell sizes take the summing branch,
    # and a centre a rounding error short of a cell edge counts in the cell beyond it.
    tol = 1e-9

    if dx >= sx - tol and dy >= sy - tol:
        ys_up = np.sort(grid.y.values)
        cx, cy = np.meshgrid(hectares.x.values, hectares.y.values)
        col = np.floor((cx - (grid.x.values.min() - dx / 2)) / dx + tol).astype(int)
        row = np.floor((cy - (ys_up[0] - dy / 2)) / dy + tol).astype(int)
        inside = (col >= 0) & (col < grid.x.size) & (row >= 0) & (row < grid.y.size)
        ha = np.nan_to_num(hectares.values)
        qa = np.nan_to_num(quality.values)
        total = np.zeros((grid.y.size, grid.x.size))
        weighted = np.zeros_like(total)
        np.add.at(total, (row[inside], col[inside]), ha[inside])
        np.add.at(weighted, (row[inside], col[inside]), (ha * qa)[inside])
        if grid.y.values[0] > grid.y.values[-1]:  # descending, like a raster
            total, weighted = total[::-1], weighted[::-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(total > 0, weighted / total, np.nan)
        return xr.DataArray(total, dims=("y", "x"), coords=coords), xr.DataArray(
            q, dims=("y", "x"), coords=coords
        )

    if dx < sx and dy < sy:
        share = (dx * dy) / (sx * sy)
        ha = hectares.sel(x=grid.x, y=grid.y, method="nearest").fillna(0.0).values * share
        q = quality.sel(x=grid.x, y=grid.y, method="nearest").values
        q = np.where(ha > 0, q, np.nan)
        return xr.DataArray(ha, dims=("y", "x"), coords=coords), xr.DataArray(
            q, dims=("y", "x"), coords=coords
        )

    raise ValueError(
        "the score grid is finer than the crop map on one axis and coarser on the other"
    )


class MonfredaSource:
    """Harvested area and census quality per crop, Monfreda et al. (2008).

    Files keep the names in Monfreda's archive:
    base_dir/{crop}_HarvestedAreaHectares.tif and
    base_dir/{crop}_DataQuality_HarvestedArea.tif (5 arc-minute, global).
    """

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = Path(base_dir)

    def filenames(self, crop: str) -> tuple[str, str]:
        """The harvested-area file and the census-quality file for a crop."""
        return f"{crop}_HarvestedAreaHectares.tif", f"{crop}_DataQuality_HarvestedArea.tif"

    def provenance(self) -> str:
        return (
            "Monfreda et al. (2008) harvested area, circa 2000 (census 1997-2003), "
            "irrigated and rain-fed together"
        )

    def _read(self, name: str, region: BoundingBox) -> xr.DataArray:
        path = self._base_dir / name
        if not path.exists():
            raise CropAreaDataNotFoundError(
                f"crop map file not found: {path} (run python scripts/ingest/download_monfreda.py)"
            )
        with rioxarray.open_rasterio(path, masked=True) as src:
            clipped = src.squeeze("band", drop=True).rio.clip_box(
                minx=region.min_lon, miny=region.min_lat, maxx=region.max_lon, maxy=region.max_lat
            )
            return clipped.drop_vars("spatial_ref", errors="ignore").load()

    def fetch(self, crop: str, region: BoundingBox) -> tuple[xr.DataArray, xr.DataArray]:
        """Hectares (missing and negative become 0) and census quality, clipped to region."""
        area_name, quality_name = self.filenames(crop)
        hectares = self._read(area_name, region)
        hectares = hectares.where(hectares > 0, 0.0)
        # No quality flag is Monfreda's 0, "missing".
        quality = self._read(quality_name, region).fillna(0.0)
        return hectares, quality

    def on_grid(self, crop: str, grid: xr.DataArray) -> CropArea:
        """The crop's area on `grid`'s cells, read over the grid's full extent (to its
        cells' outer edges).

        Raises CropAreaDataNotFoundError without the files, and ValueError for a
        grid with fewer than two cells on an axis or one area_on_grid cannot match.
        """
        dx, dy = _step(grid.x, "the score grid"), _step(grid.y, "the score grid")
        region = BoundingBox(
            min_lon=float(grid.x.min()) - dx / 2,
            min_lat=float(grid.y.min()) - dy / 2,
            max_lon=float(grid.x.max()) + dx / 2,
            max_lat=float(grid.y.max()) + dy / 2,
        )
        hectares, quality = self.fetch(crop, region)
        on_grid_ha, on_grid_q = area_on_grid(hectares, quality, grid)
        return CropArea(crop=crop, hectares=on_grid_ha, quality=on_grid_q, source=self.provenance())
