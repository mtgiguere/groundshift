"""Download the Monfreda et al. (2008) crop map that calibration anchors are judged on.

Fetches harvested area (hectares) and its census-quality layer for every crop
profile that names a monfreda_crop, from the copy at UC Davis (geodata.ucdavis.edu,
over https; the same host as WorldClim). Files keep Monfreda's names and are
saved to data/monfreda/: two 5 arc-minute GeoTIFFs per crop (about 60 MB in all
for the shipped profiles). The two archives fetched are about 226 MB and 16 MB.

Cite as: Monfreda, C., N. Ramankutty, and J. A. Foley (2008), Farming the planet:
2. Geographic distribution of crop areas, yields, physiological types, and net
primary production in the year 2000, Global Biogeochem. Cycles, 22, GB1022,
doi:10.1029/2007GB002947.

The data's own terms (USE_AGREEMENT below) do not allow re-release, so the
files are never committed to this repository.

Usage:
    python scripts/ingest/download_monfreda.py
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from groundshift.core.calibration.crop_area import MonfredaSource
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

DATA_DIR = Path(__file__).parents[2] / "data" / "monfreda"
PROFILES_DIR = Path(__file__).parents[2] / "crop_profiles"

_BASE_URL = "https://geodata.ucdavis.edu/geodata/crops/monfreda"

# Verbatim from METADATA_HarvestedAreaYield175Crops_June2018.pdf, "Use Agreement".
USE_AGREEMENT = (
    "Data may be freely downloaded for research, study, or teaching, but must be cited "
    "appropriately. Re-release of the data, or incorporation of the data into a commercial "
    "product, is allowed only with explicit permission. If you would like to request "
    "permission to use EarthStat data for another purpose, please contact us at "
    "earthstat.data@gmail.com."
)


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _crops(profiles_dir: Path) -> list[str]:
    """Unique Monfreda crop names named by the crop profiles, sorted."""
    crops = set()
    for path in Path(profiles_dir).glob("*.yaml"):
        profile = load_profile_from_yaml(path)
        if profile.get("monfreda_crop"):
            crops.add(profile["monfreda_crop"])
    return sorted(crops)


def _archive_url(kind: str) -> str:
    return f"{_BASE_URL}/Monfreda_{kind}.zip"


def _missing_files(dest_dir: Path, crops: list[str]) -> list[str]:
    # File names come from MonfredaSource, so ingest and reading cannot drift apart.
    source = MonfredaSource(dest_dir)
    names = [name for crop in crops for name in source.filenames(crop)]
    return [name for name in names if not (Path(dest_dir) / name).exists()]


# ---------------------------------------------------------------------------
# I/O boundary — not unit-tested
# ---------------------------------------------------------------------------


def download_monfreda(dest_dir: Path = DATA_DIR, profiles_dir: Path = PROFILES_DIR) -> None:
    """Download any missing crop-map layers to dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = _missing_files(dest_dir, _crops(profiles_dir))
    if not missing:
        print(f"Monfreda crop map already present at {dest_dir} — skipping download.")
        return

    print("Monfreda et al. (2008) use agreement:")
    print(f"  {USE_AGREEMENT}")
    for kind in ("HarvestedAreaHectares", "DataQuality_HarvestedArea"):
        members = [name for name in missing if name.endswith(f"_{kind}.tif")]
        if not members:
            continue
        archive = dest_dir / f"_Monfreda_{kind}.zip.part"
        print(f"Downloading {_archive_url(kind)} ...")
        urllib.request.urlretrieve(_archive_url(kind), archive)  # noqa: S310 — fixed https URL
        with zipfile.ZipFile(archive) as zf:
            for name in members:
                print(f"  Extracting {name}")
                zf.extract(name, dest_dir)
        archive.unlink()
    print("Monfreda download complete.")


if __name__ == "__main__":
    # No options; the parser answers --help, and refuses what it does not know,
    # before anything is downloaded.
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip()).parse_args()
    download_monfreda()
