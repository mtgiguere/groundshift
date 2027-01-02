"""An organisation's own monthly climate, described by a short manifest.

    dataset: Example national gridded climate v2
    period: 1991-2020
    citation: Example Met Agency (2024), doi:...
    files:                      # relative to the manifest; {month} is 01..12
      tmin: tmin_{month}.tif
      tmax: tmax_{month}.tif
      prec: prec_{month}.tif
    units:
      temperature: degC         # or K
      precipitation: mm/month   # or mm/day

Every field is required: the dataset, period and citation are printed with
every output. Data on any grid or CRS is averaged onto the grid of the
elevation source it is paired with (WorldClim's 10′ grid in the CLI), so
altitude, projections, GAEZ and anchors line up cell for cell; finer detail is
averaged away. After unit conversion the values are checked for the usual
mistakes (Kelvin labelled as °C, tmin and tmax swapped, negative or
implausibly high rainfall).
"""

import re
from pathlib import Path

import numpy as np
import rioxarray
import xarray as xr
import yaml
from rioxarray.exceptions import NoDataInBounds

from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.monthly import MonthlyClimate, MonthlyClimateProvider
from groundshift.core.grid import on_grid
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

_REQUIRED = ("dataset", "period", "citation", "files", "units")
_VARIABLES = ("tmin", "tmax", "prec")
_TEMPERATURE_OFFSET = {"degC": 0.0, "K": -273.15}
_PRECIPITATION_UNITS = ("mm/month", "mm/day")
# Days in each month, January first (a 365-day year): mm/day × days = mm/month.
_DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype="float64")

# Plausible monthly means on a 10′ grid, after conversion. These limits and the share
# below are Groundshift's choices, set wide to catch a wrong unit; no source sets them.
_TEMPERATURE_RANGE = (-90.0, 60.0)
_MAX_MONTHLY_RAIN_MM = 5000.0
# Share of cell-months where tmax may sit below tmin before calling it a swap.
_MAX_INVERTED_SHARE = 0.01


class ManifestError(ValueError):
    """The manifest or the data it points to is invalid; the message says how."""


class ManifestProvider(MonthlyClimateProvider):
    """Monthly tmin, tmax and precipitation from an organisation's GeoTIFFs.

    `grid` is the elevation source the data is regridded onto; its altitude
    then lines up with the climate exactly. Raises ManifestError for a manifest
    missing a field or giving an unknown period, file pattern or unit.
    """

    def __init__(self, manifest_path: Path, *, grid: ClimateDataSource) -> None:
        self._path = Path(manifest_path)
        self._grid = grid
        with open(self._path, encoding="utf-8") as f:
            manifest = yaml.safe_load(f) or {}
        missing = [field for field in _REQUIRED if not manifest.get(field)]
        if missing:
            raise ManifestError(f"{self._path}: missing required field(s): {', '.join(missing)}")
        self._dataset = str(manifest["dataset"])
        self._citation = str(manifest["citation"])
        self.period = self._parse_period(manifest["period"])
        self._files = self._parse_files(manifest["files"])
        self._temperature_unit, self._precipitation_unit = self._parse_units(manifest["units"])

    def provenance(self) -> str:
        start, end = self.period
        return (
            f"{self._dataset}, {start}-{end} average ({self._citation}); "
            f"averaged onto the grid of {self._grid.provenance()}"
        )

    def monthly(self, region: BoundingBox, time_range: TimeRange | None = None) -> MonthlyClimate:
        """The 12 monthly grids on the elevation source's grid, in °C and mm, for
        the manifest's one period.

        Raises ManifestError when a file has no CRS or misses the region, or the
        values fail the unit checks; FileNotFoundError when a file is missing.
        """
        template = self._grid.fetch("altitude_m", region, time_range)
        months = {name: self._read(name, region, template) for name in _VARIABLES}
        offset = _TEMPERATURE_OFFSET[self._temperature_unit]
        tmin, tmax = months["tmin"] + offset, months["tmax"] + offset
        prec = months["prec"]
        if self._precipitation_unit == "mm/day":
            prec = prec * xr.DataArray(_DAYS_IN_MONTH, dims="month", coords={"month": prec.month})
        self._check(tmin, tmax, prec)
        return MonthlyClimate(tmin=tmin, tmax=tmax, prec=prec)

    # --- manifest -------------------------------------------------------------

    def _parse_period(self, text: object) -> tuple[int, int]:
        match = re.fullmatch(r"(\d{4})-(\d{4})", str(text))
        if not match or int(match[1]) > int(match[2]):
            raise ManifestError(
                f"{self._path}: period must be START-END, e.g. 1991-2020; got {text!r}"
            )
        return int(match[1]), int(match[2])

    def _parse_files(self, files: object) -> dict[str, str]:
        if not isinstance(files, dict):
            raise ManifestError(
                f"{self._path}: files must map tmin, tmax and prec to file patterns"
            )
        parsed = {}
        for name in _VARIABLES:
            pattern = files.get(name)
            if not isinstance(pattern, str) or "{month}" not in pattern:
                raise ManifestError(
                    f"{self._path}: files.{name} must be a file pattern containing {{month}} "
                    f"(01..12), e.g. {name}_{{month}}.tif; got {pattern!r}"
                )
            parsed[name] = pattern
        return parsed

    def _parse_units(self, units: object) -> tuple[str, str]:
        units = units if isinstance(units, dict) else {}
        temperature, precipitation = units.get("temperature"), units.get("precipitation")
        if temperature not in _TEMPERATURE_OFFSET:
            raise ManifestError(
                f"{self._path}: units.temperature must be one of "
                f"{sorted(_TEMPERATURE_OFFSET)}; got {temperature!r}"
            )
        if precipitation not in _PRECIPITATION_UNITS:
            raise ManifestError(
                f"{self._path}: units.precipitation must be one of "
                f"{list(_PRECIPITATION_UNITS)}; got {precipitation!r}"
            )
        return temperature, precipitation

    # --- data -----------------------------------------------------------------

    def _read(self, name: str, region: BoundingBox, template: xr.DataArray) -> xr.DataArray:
        months = []
        for month in range(1, 13):
            path = self._path.parent / self._files[name].format(month=f"{month:02d}")
            if not path.exists():
                raise FileNotFoundError(f"{self._dataset}: file not found: {path}")
            months.append(self._regrid(path, region, template))
        return xr.concat(months, dim="month").assign_coords(month=np.arange(1, 13))

    def _regrid(self, path: Path, region: BoundingBox, template: xr.DataArray) -> xr.DataArray:
        with rioxarray.open_rasterio(path, masked=True) as opened:
            return self._regrid_open(opened, path, region, template)

    def _regrid_open(
        self, opened: xr.DataArray, path: Path, region: BoundingBox, template: xr.DataArray
    ) -> xr.DataArray:
        source = opened.squeeze("band", drop=True)
        if source.rio.crs is None:
            raise ManifestError(f"{path} has no coordinate reference system")
        try:
            # Clip first, with a margin, so a national grid is not reprojected whole.
            # The box is in EPSG:4326, so the margin is 1°.
            margin = 1.0
            source = source.rio.clip_box(
                minx=region.min_lon - margin,
                miny=region.min_lat - margin,
                maxx=region.max_lon + margin,
                maxy=region.max_lat + margin,
                crs="EPSG:4326",
            )
        except NoDataInBounds:
            raise ManifestError(f"{path} does not cover the region {region}") from None
        regridded = on_grid(source, template)
        if bool(regridded.isnull().all()):
            raise ManifestError(f"{path} does not cover the region {region}")
        return regridded.load()

    def _check(self, tmin: xr.DataArray, tmax: xr.DataArray, prec: xr.DataArray) -> None:
        """Refuse the usual unit and file mistakes, after conversion."""
        low, high = _TEMPERATURE_RANGE
        for label, values in (("tmin", tmin), ("tmax", tmax)):
            hottest = float(values.max())
            if hottest > high:
                hint = ""
                # Even the lowest value above 150: the whole grid looks like Kelvin,
                # not a few bad cells.
                if float(values.min()) > 150:
                    hint = "; these look like Kelvin: set units.temperature: K"
                raise ManifestError(
                    f"{self._dataset}: {label} reaches {hottest:.1f} °C after conversion, "
                    f"outside {low:.0f} to {high:.0f} °C{hint}"
                )
            if float(values.min()) < low:
                raise ManifestError(
                    f"{self._dataset}: {label} falls to {float(values.min()):.1f} °C, "
                    f"outside {low:.0f} to {high:.0f} °C; check units.temperature"
                )
        both = tmin.notnull() & tmax.notnull()
        inverted = float(((tmax < tmin) & both).sum()) / max(int(both.sum()), 1)
        if inverted > _MAX_INVERTED_SHARE:
            raise ManifestError(
                f"{self._dataset}: tmax is below tmin in {inverted:.0%} of cell-months; "
                "tmin and tmax may be swapped in files"
            )
        if float(prec.min()) < 0:
            raise ManifestError(f"{self._dataset}: precipitation has negative values")
        if float(prec.max()) > _MAX_MONTHLY_RAIN_MM:
            raise ManifestError(
                f"{self._dataset}: precipitation reaches {float(prec.max()):.0f} mm in a month, "
                f"above {_MAX_MONTHLY_RAIN_MM:.0f}; check units.precipitation"
            )
