"""Download WorldClim 2.1 CMIP6 downscaled monthly projections for WorldClimFutureSource.

For each CMIP6 model, scenario and 20-year period, three files: monthly minimum
temperature, maximum temperature and precipitation, 12 bands each, on the same
10 arc-minute grid as the WorldClim baseline and bias-corrected by WorldClim.
Files keep WorldClim's names and are saved to data/worldclim/future/. Each is
about 18 MB; the defaults (5 models × 2 scenarios × 3 periods × 3 variables)
are about 1.6 GB.

Source: https://www.worldclim.org/data/cmip6/cmip6climate.html (no account required).
Cite: Fick, S.E. and R.J. Hijmans, 2017. WorldClim 2: new 1km spatial resolution
climate surfaces for global land areas. International Journal of Climatology 37(12):
4302-4315; and the CMIP6 modelling groups for each model used.

Usage:
    python scripts/ingest/download_worldclim_future.py
    python scripts/ingest/download_worldclim_future.py --gcm MRI-ESM2-0 --scenario ssp585
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS, WorldClimFutureSource

DATA_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "future"
BASELINE_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"

_BASE_URL = "https://geodata.ucdavis.edu/cmip6/10m"
_DEFAULT_SCENARIOS = ["ssp245", "ssp585"]
_DEFAULT_HORIZONS = [2040, 2060, 2100]


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _download_url(gcm: str, scenario: str, filename: str) -> str:
    return f"{_BASE_URL}/{gcm}/{scenario}/{filename}"


def _missing_files(
    dest_dir: Path, gcms: list[str], scenarios: list[str], horizons: list[int]
) -> list[tuple[str, str, str]]:
    """(gcm, scenario, filename) for each wanted file not yet in dest_dir."""
    if not gcms:
        return []
    # File names come from the source, so ingest and reading cannot drift apart.
    source = WorldClimFutureSource(dest_dir, BASELINE_DIR, gcms=gcms)
    wanted = [
        (gcm, scenario, name)
        for gcm in gcms
        for scenario in scenarios
        for horizon in horizons
        for name in source.filenames(gcm, scenario, horizon)
    ]
    return [w for w in wanted if not (Path(dest_dir) / w[2]).exists()]


# ---------------------------------------------------------------------------
# I/O boundary — not unit-tested
# ---------------------------------------------------------------------------


def download_worldclim_future(
    dest_dir: Path = DATA_DIR,
    gcms: list[str] = DEFAULT_GCMS,
    scenarios: list[str] = _DEFAULT_SCENARIOS,
    horizons: list[int] = _DEFAULT_HORIZONS,
) -> None:
    """Download every missing file for these models, scenarios and periods (each
    horizon is a period's end year: 2040 is 2021-2040) to dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    missing = _missing_files(dest_dir, gcms, scenarios, horizons)
    if not missing:
        print(f"WorldClim CMIP6 data already present at {dest_dir} — skipping download.")
        return

    for i, (gcm, scenario, name) in enumerate(missing, start=1):
        print(f"[{i}/{len(missing)}] Downloading {name} ...")
        # Temporary name first, so an interrupted download never looks complete.
        partial = dest_dir / (name + ".part")
        urllib.request.urlretrieve(_download_url(gcm, scenario, name), partial)
        partial.replace(dest_dir / name)
    print("WorldClim CMIP6 download complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download WorldClim CMIP6 monthly projections.")
    parser.add_argument("--gcm", nargs="+", default=DEFAULT_GCMS, help="CMIP6 model(s).")
    parser.add_argument("--scenario", nargs="+", default=_DEFAULT_SCENARIOS)
    parser.add_argument("--horizon", nargs="+", type=int, default=_DEFAULT_HORIZONS)
    args = parser.parse_args()
    download_worldclim_future(gcms=args.gcm, scenarios=args.scenario, horizons=args.horizon)
