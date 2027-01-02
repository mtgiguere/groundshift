"""Download the WorldClim v2.1 1970-2000 normals every baseline run reads.

From the UC Davis geodata server (https):

  wc2.1_10m_bio_{1,5,6,10,12}.tif  — bioclim layers, read only by the tests that check
                                      our own bioclim variables against WorldClim's
  wc2.1_10m_elev.tif               — elevation (m)
  wc2.1_10m_{tmin,tmax,prec}_MM.tif — monthly normals (WorldClimNormalsProvider)
  wc2.1_10m_vapr_MM.tif            — monthly vapour pressure (kPa), for the
                                      relative humidity GAEZ limits its perennials by
                                      (core/envelope/humidity.py) and
                                      Penman-Monteith ET0 reads
  wc2.1_10m_{srad,wind}_MM.tif      — monthly solar radiation (kJ m-2 day-1)
                                      and wind speed (m/s), for Penman-Monteith
                                      ET0 (core/envelope/et0.py)

Files land in data/worldclim/10m/ relative to the project root.
Re-running is safe: only missing files are downloaded, one archive at a time.

Usage:
    python scripts/ingest/download_worldclim.py
"""

import argparse
import urllib.request
import zipfile
from pathlib import Path

# WorldClim v2.1 files are served from UC Davis. Resolution "10m" (10 arc-minutes,
# about 18 km, ~340 km², at the equator) is the coarsest available — fast to
# download, sufficient for regional crop suitability analysis. Finer resolutions
# (5m, 2.5m, 30s) follow the same URL pattern and file naming convention.
_BASE_URL = "https://geodata.ucdavis.edu/climate/worldclim/2_1/base"

# Hardcoded destination: base climate data always lives here.
# WorldClimSource is constructed with this path by convention.
DATA_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"


def _bio_url(resolution: str) -> str:
    return f"{_BASE_URL}/wc2.1_{resolution}_bio.zip"


def _elev_url(resolution: str) -> str:
    return f"{_BASE_URL}/wc2.1_{resolution}_elev.zip"


def _expected_filenames(resolution: str) -> list[str]:
    # Exactly the files WorldClimSource needs — bio_1 (mean annual temp),
    # bio_5 (max temp of the warmest month), bio_6 (min temp of the coldest
    # month), bio_10 (mean temp of the warmest quarter), bio_12 (annual
    # precipitation), and elev (altitude).
    return [
        f"wc2.1_{resolution}_bio_1.tif",
        f"wc2.1_{resolution}_bio_5.tif",
        f"wc2.1_{resolution}_bio_6.tif",
        f"wc2.1_{resolution}_bio_10.tif",
        f"wc2.1_{resolution}_bio_12.tif",
        f"wc2.1_{resolution}_elev.tif",
    ]


_MONTHLY_VARIABLES = ("tmin", "tmax", "prec", "vapr", "srad", "wind")


def _monthly_url(variable: str, resolution: str) -> str:
    return f"{_BASE_URL}/wc2.1_{resolution}_{variable}.zip"


def _monthly_filenames(resolution: str) -> list[str]:
    # Monthly normals WorldClimNormalsProvider reads: minimum and maximum
    # temperature and precipitation for each month of 1970-2000; vapour
    # pressure for WorldClimHumiditySource; and vapour pressure, solar radiation
    # and wind for Penman-Monteith ET0 (WorldClimPenmanMonteithData).
    return [
        f"wc2.1_{resolution}_{variable}_{month:02d}.tif"
        for variable in _MONTHLY_VARIABLES
        for month in range(1, 13)
    ]


def _all_files_present(dest_dir: Path, resolution: str) -> bool:
    names = _expected_filenames(resolution) + _monthly_filenames(resolution)
    return all((dest_dir / name).exists() for name in names)


def _download_and_extract(url: str, members: list[str], dest_dir: Path) -> None:
    """Fetch one zip, extract the named members into dest_dir, delete the zip."""
    zip_path = dest_dir / "_tmp_download.zip"
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, zip_path)  # noqa: S310 — URL is a hardcoded constant
    with zipfile.ZipFile(zip_path) as zf:
        for member in members:
            print(f"  Extracting {member}")
            zf.extract(member, dest_dir)
    zip_path.unlink()


def download_worldclim(dest_dir: Path = DATA_DIR, resolution: str = "10m") -> None:
    """Download every file listed in the module docstring that dest_dir lacks."""
    if _all_files_present(dest_dir, resolution):
        print(f"WorldClim data already present in {dest_dir} — nothing to do.")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading WorldClim v2.1 ({resolution}) -> {dest_dir}")

    def missing(members: list[str]) -> bool:
        return not all((dest_dir / name).exists() for name in members)

    # Bio variables: the full zip contains all 19 bioclimatic variables; we
    # extract only the ones WorldClimSource reads (taken from the same list the
    # presence check uses, so the two cannot drift).
    bio = [name for name in _expected_filenames(resolution) if "_bio_" in name]
    if missing(bio):
        _download_and_extract(url=_bio_url(resolution), members=bio, dest_dir=dest_dir)

    # Elevation: single-file zip.
    elev = [f"wc2.1_{resolution}_elev.tif"]
    if missing(elev):
        _download_and_extract(url=_elev_url(resolution), members=elev, dest_dir=dest_dir)

    # Monthly normals: one zip per variable, 12 files each.
    for variable in _MONTHLY_VARIABLES:
        months = [n for n in _monthly_filenames(resolution) if f"_{variable}_" in n]
        if missing(months):
            _download_and_extract(
                url=_monthly_url(variable, resolution), members=months, dest_dir=dest_dir
            )

    print("Done.")


if __name__ == "__main__":
    # No options; the parser answers --help, and refuses what it does not know,
    # before anything is downloaded.
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip()).parse_args()
    download_worldclim()
