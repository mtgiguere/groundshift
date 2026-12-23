"""A run's results as GIS files, for QGIS, ArcGIS Pro or any GIS.

Grids are written as GeoTIFF and calibration anchors as a GeoPackage: both
open natively in QGIS and ArcGIS Pro. Every layer carries the run's
provenance in its metadata (the data, caveats and plugins the console
prints), and the folder holds run.json, listing every file, and report.txt,
the report exactly as printed. A layer taken out of the folder still says
where it came from.

Nothing is written until the run finishes, and a folder that already holds
files is refused, so one run's layers are never mixed with another's.
"""

from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_SPATIAL_DIMS = (("y", "x"), ("lat", "lon"))
# List fields are tagged one item per key: caveat_1, caveat_2, ...
_SINGULAR = {"caveats": "caveat", "plugins": "plugin", "seasons": "season"}
REPORT = "report.txt"
# What a raster layer holds, so a tool can style it without reading its name:
# run.json gives each layer's kind (anchors are "anchors").
KINDS = ("suitability", "change", "opportunity", "loss", "divergence", "trend")
RECORD = "run.json"


def _version() -> str:
    try:
        return metadata.version("groundshift")
    except metadata.PackageNotFoundError:
        return "unknown (not installed as a package)"


class GisOutput:
    """One run's GIS files: layers are collected as the run goes, written by finish()."""

    def __init__(self, folder: Path, *, crs_if_unset: str | None = None) -> None:
        """crs_if_unset: the CRS of grids that carry none, named by the caller
        (Groundshift's climate grids are all longitude/latitude).

        Raises FileExistsError if the folder exists and holds anything.
        """
        self._folder = Path(folder)
        if self._folder.exists() and any(self._folder.iterdir()):
            raise FileExistsError(
                f"Output folder {self._folder} is not empty; choose a new one, so this "
                "run's files are not mixed with an earlier run's."
            )
        self._crs_if_unset = crs_if_unset
        self._about: dict = {}
        self._rasters: list[tuple[str, xr.DataArray, str, str]] = []
        self._anchors: list[tuple[tuple[float, float, float, float], dict]] | None = None

    def about(self, **fields) -> None:
        """Provenance shared by every layer: strings, or lists of strings."""
        self._about = dict(fields)

    def raster(self, name: str, data: xr.DataArray, what: str, *, kind: str) -> None:
        """Add a grid as {name}.tif: `what` says what it holds, `kind` is one of KINDS.

        Raises ValueError for a name already taken or not lower-case letters,
        digits, _ . -; an unknown kind; or a grid that cannot be placed (no y/x
        or lat/lon, not two-dimensional, under 2 by 2 cells, or no CRS and none
        named).
        """
        if kind not in KINDS:
            raise ValueError(f"Layer '{name}': kind '{kind}' is not one of {KINDS}")
        self._claim(f"{name}.tif")
        self._rasters.append((name, self._on_map(data, name), what, kind))

    def anchors(self, rows: list[tuple[tuple[float, float, float, float], dict]]) -> None:
        """rows: (bbox as min_lon, min_lat, max_lon, max_lat; attributes)."""
        self._claim("anchors.gpkg")
        self._anchors = rows

    def finish(self, report: str) -> None:
        """Write every layer, report.txt (`report`, the report as printed) and run.json."""
        self._folder.mkdir(parents=True, exist_ok=True)
        layers = []
        for name, data, what, kind in self._rasters:
            self._write_raster(self._folder / f"{name}.tif", data, what)
            layers.append({"file": f"{name}.tif", "what": what, "type": "raster", "kind": kind})
        if self._anchors is not None:
            self._write_anchors(self._folder / "anchors.gpkg")
            layers.append(
                {
                    "file": "anchors.gpkg",
                    "what": "calibration anchors",
                    "type": "vector",
                    "kind": "anchors",
                }
            )
        (self._folder / REPORT).write_text(report, encoding="utf-8")
        record = {
            "groundshift": _version(),
            "about": self._about,
            "layers": layers,
            "report": REPORT,
        }
        (self._folder / RECORD).write_text(
            json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8"
        )

    # -- helpers ---------------------------------------------------------------

    def _claim(self, filename: str) -> None:
        stem = filename.rsplit(".", 1)[0]
        if not _NAME.match(stem):
            raise ValueError(f"Layer name '{stem}': lower-case letters, digits, _ . - only")
        taken = {f"{n}.tif" for n, *_ in self._rasters}
        if self._anchors is not None:
            taken.add("anchors.gpkg")
        if filename in taken:
            raise ValueError(f"A layer named '{filename}' is already in this run.")

    def _on_map(self, data: xr.DataArray, name: str) -> xr.DataArray:
        dims = next((d for d in _SPATIAL_DIMS if set(d) <= set(data.dims)), None)
        if dims is None:
            raise ValueError(
                f"Layer '{name}' has no map coordinates (y/x or lat/lon); it cannot be placed."
            )
        if data.ndim != 2:
            raise ValueError(
                f"Layer '{name}' has dimensions {data.dims}; a layer holds one value per cell."
            )
        y, x = dims
        if data.sizes[y] < 2 or data.sizes[x] < 2:
            # GDAL would write it with no georeference at all, and say nothing.
            raise ValueError(
                f"Layer '{name}' is {data.sizes[y]} by {data.sizes[x]} cells; at least 2 by 2 "
                "are needed to know its cell size."
            )
        data = data.rio.set_spatial_dims(x_dim=x, y_dim=y)
        if data.rio.crs is None:
            if self._crs_if_unset is None:
                raise ValueError(
                    f"Layer '{name}' has no coordinate reference system, and none was named."
                )
            data = data.rio.write_crs(self._crs_if_unset)
        # North up: GIS tools expect the first row to be the northernmost.
        return data.sortby(y, ascending=False)

    def _tags(self, what: str) -> dict[str, str]:
        """A GeoTIFF's metadata: what the layer holds, then the run's provenance."""
        tags = {"layer": what}
        for key, value in self._about.items():
            if isinstance(value, (list, tuple)):
                singular = _SINGULAR.get(key, key)
                if not value:
                    tags[key] = "none"
                for i, item in enumerate(value, 1):
                    tags[f"{singular}_{i}"] = str(item)
            else:
                tags[key] = str(value)
        tags["report"] = REPORT
        tags["created_by"] = f"Groundshift {_version()}"
        return tags

    def _write_raster(self, path: Path, data: xr.DataArray, what: str) -> None:
        if data.dtype == bool:
            out = data.astype("uint8")
            nodata = None
        else:
            out = data.astype("float32")
            nodata = np.nan
        # Attributes from the source files (scale_factor, add_offset, ...) are
        # not this layer's; only its description goes with it.
        out = out.copy()
        out.attrs = {"long_name": what}
        out.encoding = {}
        if nodata is not None:
            out = out.rio.write_nodata(nodata, encoded=False)
        out.rio.to_raster(path, compress="deflate", tags=self._tags(what))

    def _write_anchors(self, path: Path) -> None:
        import geopandas as gpd
        from shapely.geometry import box

        rows = self._anchors or []
        frame = gpd.GeoDataFrame(
            [attrs for _, attrs in rows],
            geometry=[box(*bbox) for bbox, _ in rows],
            crs="EPSG:4326",
        )
        frame.to_file(path, layer="anchors", driver="GPKG")
