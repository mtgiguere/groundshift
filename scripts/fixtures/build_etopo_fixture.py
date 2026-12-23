"""Build the offline elevation fixture from ETOPO1 (tests/fixtures/etopo/).

Climate alone cannot place a cell in GAEZ's thermal climates, which correct
monthly temperatures to sea level (GAEZ v4 Table 3-1), so the offline tests on
the CRU TS fixture (tests/fixtures/cruts/) need altitude on the same 0.5° grid.

ETOPO1 (NOAA; Amante & Eakins 2009) "may be used and redistributed for free"
(its licence statement). Each place's box is read from NOAA's ERDDAP server over
https at build time only; CI reads the committed files. Each 0.5° cell gets the
mean of ETOPO1's 1′ nodes inside it, from its lower edge up to but not including
its upper edge, counting only nodes at or above sea level: ETOPO1 also holds the
ocean floor, and a coastal cell's altitude is that of its land (as WorldClim's
elevation is).

Usage:

    python scripts/fixtures/build_etopo_fixture.py DOWNLOAD_DIR \
        tests/fixtures/cruts tests/fixtures/etopo

DOWNLOAD_DIR receives one ERDDAP subset per place (kept, so a rebuild needs no
network); the grid and box of each place come from its CRU TS fixture file.
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"
HALF_CELL = 0.25  # half of a CRU TS 0.5° cell
_EDGE = 1e-6  # node coordinates are minutes in floating point

NOTICE = """\
# ETOPO1 elevation fixture

Altitude (m) of each 0.5° cell of the CRU TS climate fixture
(`tests/fixtures/cruts/`), for offline tests that place cells in GAEZ's thermal
climates (`tests/unit/science/`): the mean of ETOPO1's 1′ nodes in the cell, from
its lower edge up to but not including its upper edge, land only (nodes at or
above sea level).

**Source:** Amante, C. & Eakins, B.W. (2009) ETOPO1 1 Arc-Minute Global Relief
Model: Procedures, Data Sources and Analysis. NOAA Technical Memorandum NESDIS
NGDC-24, doi:10.7289/V5C8276M. Ice Surface version, read from NOAA's ERDDAP
server (dataset etopo180).

**Licence:** "The data may be used and redistributed for free but is not
intended for legal use, since it may contain inaccuracies." (the dataset's
licence statement). This covers the files in this folder only, not
Groundshift's code.

Rebuild: `python scripts/fixtures/build_etopo_fixture.py DOWNLOAD_DIR
tests/fixtures/cruts tests/fixtures/etopo`
"""


def subset_url(bbox: tuple[float, float, float, float]) -> str:
    """ERDDAP's URL for ETOPO1 altitude over [min_lon, min_lat, max_lon, max_lat]."""
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    return f"{ERDDAP}?altitude%5B({min_lat}):1:({max_lat})%5D%5B({min_lon}):1:({max_lon})%5D"


def cell_means(altitude: xr.DataArray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The land mean of the nodes in each 0.5° cell centred on (y, x)."""
    lat = altitude["latitude"].values
    lon = altitude["longitude"].values
    values = np.where(altitude.values >= 0.0, altitude.values, np.nan)
    out = np.full((len(y), len(x)), np.nan)
    for i, cy in enumerate(y):
        rows = (lat >= cy - HALF_CELL - _EDGE) & (lat < cy + HALF_CELL - _EDGE)
        for j, cx in enumerate(x):
            cols = (lon >= cx - HALF_CELL - _EDGE) & (lon < cx + HALF_CELL - _EDGE)
            cell = values[np.ix_(rows, cols)]
            if np.isfinite(cell).any():
                out[i, j] = np.nanmean(cell)
    return out


# ---------------------------------------------------------------------------
# I/O boundary — not unit-tested
# ---------------------------------------------------------------------------


def _download(url: str, path: Path) -> None:
    """Fetch url to path over https only, unless path is there already; the file
    appears at path only once it is whole."""
    if path.exists():
        return
    with urllib.request.urlopen(url, timeout=300) as response:
        if not response.geturl().startswith("https://"):
            raise RuntimeError(f"{url} was redirected off https: {response.geturl()}")
        partial = path.with_suffix(".part")
        partial.write_bytes(response.read())
    partial.replace(path)


def build(download_dir: Path, cru_dir: Path, out_dir: Path) -> None:
    """Write out_dir/{place}.nc (altitude_m, metres; dims y, x) for every CRU TS fixture
    file in cru_dir, on its grid, and the NOTICE.md that carries the licence."""
    download_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for climate_file in sorted(cru_dir.glob("*.nc")):
        place = climate_file.stem
        with xr.open_dataset(climate_file) as climate:
            y, x = climate["y"], climate["x"]
            bbox = [float(v) for v in climate.attrs["bbox"]]
            y.load(), x.load()  # before the file closes
        subset = download_dir / f"{place}.nc"
        _download(subset_url(bbox), subset)
        with xr.open_dataset(subset) as etopo:
            means = cell_means(etopo["altitude"].load(), y.values, x.values)
        grid = xr.Dataset(
            {"altitude_m": (("y", "x"), means.astype("float32"))},
            coords={"y": y, "x": x},
            attrs={
                "place": place,
                "bbox": bbox,
                "source": "ETOPO1 Ice Surface, NOAA (Amante & Eakins 2009), via ERDDAP etopo180",
                "method": "land mean of 1' nodes per 0.5 degree cell, [lower, upper) edges",
                "licence": "may be used and redistributed for free (ETOPO1 licence statement)",
            },
        )
        grid.to_netcdf(out_dir / f"{place}.nc", encoding={"altitude_m": {"zlib": True}})
        print(f"{place}: {np.nanmin(means):.0f}-{np.nanmax(means):.0f} m")
    (out_dir / "NOTICE.md").write_text(NOTICE, encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
