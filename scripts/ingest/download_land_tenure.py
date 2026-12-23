"""
National land tenure insecurity from Prindex round two (2023-2024).

Prindex (https://www.prindex.net) surveys adults in 108 countries, mostly
through the Gallup World Poll. It asks: "In the next five years, how likely or
unlikely is it that you could lose the right to use this property, or part of
this property, against your will?" Adults answering "likely" or "very likely"
about at least one property are tenure insecure (codebook variable
allprop_security, value 0).

This script downloads the round two microdata (CSV, about 6 MB zipped),
computes each country's weighted share of insecure adults, and writes
data/context/prindex_2024_national.json for prescribe's context lines
(groundshift/core/context/land_tenure.py).

Method, from the Prindex codebook (Revision 2, 10 October 2024): adults 18 and
over only (age_18_plus 1; round two also has 15-17 year olds), weighted by
PRINDEX_WT ("can be used for country level analysis"), with "don't know /
refused" counted among all adults. This reproduces Prindex's published figures:
23% of adults across the 108 countries (with PRINDEX_WT_global) and Madagascar
19% (tests/integration/test_prindex_real_data.py).

Licence: CC BY-NC 4.0 (https://www.prindex.net/terms-and-conditions):
non-commercial use, with attribution. The data stays on your machine; it is
not part of this repository.

Usage:
    python scripts/ingest/download_land_tenure.py
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parents[2] / "data" / "context"

# The downloads page links here; it redirects to Prindex's own storage.
PRINDEX_URL = "https://www.prindex.net/documents/763/20240910_public_R2_Round_2_csv.zip"
ZIP_NAME = "prindex_round2_csv.zip"
CSV_NAME = "20240910_public_R2.csv"
OUTPUT_NAME = "prindex_2024_national.json"
SOURCE = "Prindex round two (2023-2024)"
LICENSE = "CC BY-NC 4.0"

_COLUMNS = ["ISO_Alpha_3_code", "age_18_plus", "allprop_security", "PRINDEX_WT"]
_ADULT = "1"  # age_18_plus: 0 = 15-17, 1 = 18 and over, 100 = refused
_INSECURE = "0"  # allprop_security: 0 insecure, 1 secure, 2 don't know / refused
# Every answer counts, "don't know / refused" too, as Prindex counts it among all adults.
_ANSWERED = {"0", "1", "2"}


# ---------------------------------------------------------------------------
# Pure helpers — unit-tested
# ---------------------------------------------------------------------------


def _adults(frame: pd.DataFrame) -> pd.DataFrame:
    """Respondents 18 and over with an allprop_security answer (_ANSWERED)."""
    return frame[(frame["age_18_plus"] == _ADULT) & frame["allprop_security"].isin(_ANSWERED)]


def insecure_share(frame: pd.DataFrame, weight: str = "PRINDEX_WT") -> float:
    """Weighted share (0-1) of adults insecure about at least one property."""
    adults = _adults(frame)
    weights = pd.to_numeric(adults[weight])
    insecure = adults["allprop_security"] == _INSECURE
    return float((weights * insecure).sum() / weights.sum())


def national_shares(frame: pd.DataFrame) -> dict[str, dict]:
    """{ISO3: {"insecure": share, "adults": adults surveyed}} for every country."""
    adults = _adults(frame)
    return {
        iso3: {"insecure": insecure_share(group), "adults": len(group)}
        for iso3, group in adults.groupby("ISO_Alpha_3_code", sort=False)
    }


def write_national_shares(zip_path: Path, out_path: Path) -> Path:
    """Write every country's share, with its source, licence and method, as JSON."""
    with zipfile.ZipFile(zip_path) as zf, zf.open(CSV_NAME) as f:
        frame = pd.read_csv(f, usecols=_COLUMNS, dtype=str, keep_default_na=False)
    data = {
        "source": SOURCE,
        "url": PRINDEX_URL,
        "license": LICENSE,
        "method": (
            "Weighted (PRINDEX_WT) share of adults 18+ with allprop_security 0 "
            "(insecure about at least one property), don't know counted among all adults"
        ),
        "countries": {
            iso3: {"insecure": round(v["insecure"], 4), "adults": v["adults"]}
            for iso3, v in national_shares(frame).items()
        },
    }
    out_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# I/O boundary
# ---------------------------------------------------------------------------


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another https address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise OSError(f"Refusing a redirect off https: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str):
    # prindex.net refuses Python's default user agent; say plainly what is asking.
    request = urllib.request.Request(url, headers={"User-Agent": "groundshift-ingest"})
    return urllib.request.build_opener(_HttpsOnlyRedirect).open(request, timeout=300)


def download(dest: Path, url: str = PRINDEX_URL) -> Path:
    """Fetch url to dest, over https only, redirects included (OSError otherwise)."""
    with _open(url) as response:
        if not response.geturl().startswith("https://"):
            raise OSError(f"Download ended off https: {response.geturl()}")
        dest.write_bytes(response.read())
    return dest


def download_land_tenure(dest_dir: Path = DATA_DIR) -> Path:
    """Download the microdata unless its zip is there, then write the national shares;
    returns the JSON's path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / ZIP_NAME
    if not zip_path.exists():
        print(f"Downloading {PRINDEX_URL} ...")
        download(zip_path)
    out = write_national_shares(zip_path, dest_dir / OUTPUT_NAME)
    count = len(json.loads(out.read_text(encoding="utf-8"))["countries"])
    print(f"Wrote {count} countries to {out} ({SOURCE}, {LICENSE}).")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--dest-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    download_land_tenure(args.dest_dir)


if __name__ == "__main__":
    main()
