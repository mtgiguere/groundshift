"""Build the offline real-climate fixture from CRU TS 4.10 (tests/fixtures/cruts/).

CI runs without network access to outside data servers, and WorldClim's terms
do not state that its files may be redistributed. CRU TS (Climatic Research
Unit, University of East Anglia) is published under the Open Database License,
with contents under the Database Contents License: redistribution is allowed
with attribution, and a derived database (these clips) stays under the ODbL.
WorldClim's historical monthly weather is itself downscaled from CRU TS.

For each place below, this writes the 1981-2000 mean of each calendar month of
minimum and maximum temperature (°C), precipitation (mm/month), vapour
pressure (kPa, from CRU's hPa, as WorldClim's vapr is given) and potential
evapotranspiration (mm/day, as CRU gives it) on CRU's 0.5° grid, clipped to the
place's box. CRU's PET "is calculated using the Penman-Monteith formula" of
FAO-56 (Harris et al. 2020, Methods) from its temperature, vapour pressure and
cloud cover, with "static ... 1961-90 average wind field values": the offline
tests use it as their reference ET0, since CRU TS has no radiation or wind.

Usage (CRU's per-decade files, downloaded from
https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10/):

    python scripts/fixtures/build_cruts_fixture.py CRU_DIR tests/fixtures/cruts

CRU_DIR holds cru_ts4.10.{1981.1990,1991.2000}.{tmn,tmx,pre,vap,pet}.dat.nc.gz.
"""

import gzip
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

VERSION = "4.10"
DECADES = ("1981.1990", "1991.2000")
PERIOD = ("1981-01-01", "2000-12-31")
VARIABLES = {"tmin": "tmn", "tmax": "tmx", "prec": "pre", "vapr": "vap", "pet": "pet"}
# CRU's vapour pressure is in hPa; WorldClim's, and FAO-56's, in kPa.
SCALE = {"vapr": 0.1}

# [min_lon, min_lat, max_lon, max_lat]. Crop regions, calibration anchors,
# and places a crop cannot grow; wide enough for several 0.5° cells.
PLACES: dict[str, tuple[float, float, float, float]] = {
    "sidama": (37.0, 5.0, 40.0, 9.0),  # coffee origin anchor
    "huila": (-76.5, 1.5, -74.5, 3.0),  # coffee production anchor
    "central_america_pacific": (-90.0, 13.0, -87.0, 15.0),  # coffee stress anchor
    "iowa": (-95.5, 41.0, -91.5, 43.5),  # maize origin anchor
    "beauce": (1.0, 47.5, 2.5, 49.0),  # wheat
    "pampas": (-62.0, -36.0, -60.0, -34.0),  # wheat
    "arsi": (38.5, 7.0, 40.0, 8.5),  # wheat, Ethiopian highlands
    "punjab": (73.0, 29.0, 77.0, 32.5),  # wheat, irrigated anchor
    "kansas": (-100.0, 37.5, -98.0, 39.0),  # winter wheat
    "bordeaux": (-1.5, 44.0, 0.0, 45.5),  # wine grape origin anchor (widened)
    "mosel": (6.5, 49.5, 7.5, 50.5),  # wine grape
    "cote_divoire_southwest": (-7.5, 5.0, -5.0, 7.0),  # cacao origin anchor
    "ghana_ashanti": (-3.0, 5.5, -1.0, 7.5),  # cacao production anchor
    "sulawesi_palu": (120.0, -2.5, 122.5, 0.0),  # cacao stress anchor
    "amazon": (-65.0, -5.0, -60.0, 0.0),
    "sahara": (5.0, 22.0, 10.0, 26.0),
    "congo": (20.0, -2.0, 24.0, 2.0),
    "siberia": (100.0, 60.0, 110.0, 65.0),
}

NOTICE = """\
# CRU TS {version} climate fixture

Small clips of CRU TS {version} (Climatic Research Unit, University of East
Anglia): the 1981-2000 mean of each calendar month of minimum and maximum
temperature (°C), precipitation (mm/month), vapour pressure (kPa; CRU's hPa
divided by 10) and potential evapotranspiration (mm/day; CRU's Penman-Monteith,
Harris et al. 2020), 0.5° grid, around the places
listed in `scripts/fixtures/build_cruts_fixture.py`. Used by offline tests that
run the engine on real climate (`tests/unit/science/`).

**Source:** Harris, I., Osborn, T.J., Jones, P. & Lister, D. (2020) Version 4 of
the CRU TS monthly high-resolution gridded multivariate climate dataset.
Scientific Data 7, 109. https://doi.org/10.1038/s41597-020-0453-3. Data:
https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/

**Licence:** the CRU TS datasets are made available under the Open Database
License (http://opendatacommons.org/licenses/odbl/1.0/); rights in their
individual contents under the Database Contents License
(http://opendatacommons.org/licenses/dbcl/1.0/). These clips are a derived
database and are released under the same licences, with attribution to the
Climatic Research Unit, University of East Anglia. This licence covers the
files in this folder only, not Groundshift's code.

Rebuild: `python scripts/fixtures/build_cruts_fixture.py CRU_DIR tests/fixtures/cruts`
"""


def _open(cru_dir: Path, var: str, scratch: Path) -> xr.DataArray:
    """One CRU variable's 1981-2000 mean of each calendar month (dims month, lat, lon),
    in CRU's units, from its gzipped decade files (unzipped into scratch)."""
    parts = []
    for decade in DECADES:
        name = f"cru_ts{VERSION}.{decade}.{var}.dat.nc"
        plain = scratch / name
        with gzip.open(cru_dir / f"{name}.gz", "rb") as src, open(plain, "wb") as dst:
            shutil.copyfileobj(src, dst)
        parts.append(xr.open_dataset(plain)[var].load())
    series = xr.concat(parts, dim="time").sel(time=slice(*PERIOD))
    if series.sizes["time"] != 240:
        raise ValueError(f"{var}: expected 240 months for 1981-2000, got {series.sizes['time']}")
    return series.groupby("time.month").mean("time")


def _normals(cru_dir: Path, scratch: Path) -> dict[str, xr.DataArray]:
    """Every variable under our name, in our units (SCALE)."""
    return {
        ours: _open(cru_dir, theirs, scratch) * SCALE.get(ours, 1.0)
        for ours, theirs in VARIABLES.items()
    }


def build(cru_dir: Path, out_dir: Path) -> None:
    """Write out_dir/{place}.nc for every place (dims month, y, x; float32) and the
    NOTICE.md that carries the licence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        # _open loads each grid into memory, so the unzipped files can go.
        normals = _normals(cru_dir, Path(tmp))
    for place, (min_lon, min_lat, max_lon, max_lat) in PLACES.items():
        clip = xr.Dataset(
            {
                name: grid.sel(lat=slice(min_lat, max_lat), lon=slice(min_lon, max_lon))
                .rename(lat="y", lon="x")
                .astype("float32")
                for name, grid in normals.items()
            }
        )
        if not np.isfinite(clip["tmin"].values).any():
            raise ValueError(f"{place}: no land cells in its box")
        clip.attrs = {
            "place": place,
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "source": f"CRU TS {VERSION}, Climatic Research Unit, University of East Anglia "
            "(Harris et al. 2020, Sci. Data 7:109)",
            "period": "1981-2000 mean of each calendar month",
            "licence": "Open Database License 1.0; contents: Database Contents License 1.0",
        }
        encoding = {name: {"zlib": True, "complevel": 9} for name in clip.data_vars}
        clip.to_netcdf(out_dir / f"{place}.nc", encoding=encoding)
    (out_dir / "NOTICE.md").write_text(NOTICE.format(version=VERSION), encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
