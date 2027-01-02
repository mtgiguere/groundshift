"""The land tenure method reproduces Prindex's own published figures.

Prindex's data page gives 23% of adults across its 108 countries feeling
insecure about their land or property (2024 round), and its country map
gives Madagascar 19% for 2024. Computed from the round two microdata the way
scripts/ingest/download_land_tenure.py computes every country, both come out
the same; leaving "don't know" out of the denominator would give 24%.

Requires the Prindex download (python scripts/ingest/download_land_tenure.py);
skipped when it is missing.
"""

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from scripts.ingest.download_land_tenure import CSV_NAME, ZIP_NAME, insecure_share

_ZIP = Path(__file__).parents[2] / "data" / "context" / ZIP_NAME


@pytest.fixture(scope="module")
def frame():
    if not _ZIP.exists():
        pytest.skip("Prindex data missing — run python scripts/ingest/download_land_tenure.py")
    cols = [
        "ISO_Alpha_3_code",
        "age_18_plus",
        "allprop_security",
        "PRINDEX_WT",
        "PRINDEX_WT_global",
    ]
    with zipfile.ZipFile(_ZIP) as zf, zf.open(CSV_NAME) as f:
        return pd.read_csv(f, usecols=cols, dtype=str, keep_default_na=False)


@pytest.mark.integration
def test_the_global_share_is_prindex_s_23_percent(frame):
    assert round(100 * insecure_share(frame, weight="PRINDEX_WT_global")) == 23


@pytest.mark.integration
def test_madagascar_is_prindex_s_19_percent(frame):
    madagascar = frame[frame["ISO_Alpha_3_code"] == "MDG"]
    assert round(100 * insecure_share(madagascar)) == 19


@pytest.mark.integration
def test_108_countries(frame):
    assert frame["ISO_Alpha_3_code"].nunique() == 108
