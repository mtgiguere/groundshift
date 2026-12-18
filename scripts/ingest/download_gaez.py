"""Download FAO GAEZ v5 crop suitability layers for use with GaezSource.

Fetches the global 5 arc-minute crop suitability index (mapset RES05-SXX) for
the 1981–2000 AgERA5 baseline at low input, rain-fed (LRLM) for every crop
profile that names a gaez_crop_code. Files keep FAO's names and are saved to
data/gaez/. Each is about 1.4 MB.

Source: FAO public Google Cloud Storage bucket fao-gismgr-gaez-v5-data
(no account required). License: CC BY 4.0. Cite as FAO & IIASA, Global
Agro-Ecological Zones version 5 (GAEZ v5).

Usage:
    python scripts/ingest/download_gaez.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.core.reference.gaez_source import GaezSource

DATA_DIR = Path(__file__).parents[2] / "data" / "gaez"
PROFILES_DIR = Path(__file__).parents[2] / "crop_profiles"

_BUCKET_URL = "https://storage.googleapis.com/fao-gismgr-gaez-v5-data/DATA/GAEZ-V5/MAPSET/RES05-SXX"


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _crop_codes(profiles_dir: Path) -> list[str]:
    """Unique GAEZ crop codes named by the crop profiles, sorted."""
    codes = set()
    for path in Path(profiles_dir).glob("*.yaml"):
        profile = load_profile_from_yaml(path)
        if "gaez_crop_code" in profile:
            codes.add(profile["gaez_crop_code"])
    return sorted(codes)


def _download_url(filename: str) -> str:
    return f"{_BUCKET_URL}/{filename}"


def _missing_files(dest_dir: Path, crop_codes: list[str]) -> list[str]:
    # File names come from GaezSource, so ingest and reading cannot drift apart.
    source = GaezSource(dest_dir)
    names = [source.filename(code) for code in crop_codes]
    return [name for name in names if not (Path(dest_dir) / name).exists()]


# ---------------------------------------------------------------------------
# I/O boundary — not unit-tested
# ---------------------------------------------------------------------------


def download_gaez(dest_dir: Path = DATA_DIR, profiles_dir: Path = PROFILES_DIR) -> None:
    """Download any missing GAEZ v5 baseline layers to dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = _missing_files(dest_dir, _crop_codes(profiles_dir))
    if not missing:
        print(f"GAEZ v5 data already present at {dest_dir} — skipping download.")
        return

    for name in missing:
        print(f"Downloading {name} ...")
        # Write to a temporary name first so an interrupted download never
        # leaves a truncated file that looks complete.
        partial = dest_dir / (name + ".part")
        urllib.request.urlretrieve(_download_url(name), partial)
        partial.replace(dest_dir / name)
        print(f"  -> {dest_dir / name}")
    print("GAEZ v5 download complete.")


if __name__ == "__main__":
    download_gaez()
