"""The Hargreaves caveat's figures, rerun: scripts/check_et0.py on real data.

The caveat printed with every dry-month result states how far Hargreaves ET0
ran from FAO-56 Penman-Monteith in each region and how often that changed the
dry-month count. This reruns the check and fails if the caveat no longer says
what the data show.

Requires WorldClim 10′ monthly normals (python scripts/ingest/download_worldclim.py)
and srad, wind and vapr (python -m scripts.check_et0 --download); skipped when
they are missing.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.calculators import load_calculators
from scripts.check_et0 import input_filenames, region_stats

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
_REGIONS = {"ethiopia": "Ethiopia", "colombia": "Colombia", "central_america": "Central America"}
_CAVEAT = load_calculators()["dry_months"].caveat


@pytest.fixture(scope="module")
def stats():
    needed = [*input_filenames(), "wc2.1_10m_tmin_01.tif", "wc2.1_10m_elev.tif"]
    if not all((_DIR / name).exists() for name in needed):
        pytest.skip("WorldClim inputs missing — run python -m scripts.check_et0 --download")
    return {region: region_stats(region, _DIR) for region in _REGIONS}


@pytest.mark.integration
@pytest.mark.parametrize("region", list(_REGIONS))
def test_the_caveat_states_how_far_hargreaves_ran_in_each_region(stats, region):
    percents = [
        round(100 * (s["hargreaves_mm"] / s["penman_monteith_mm"] - 1)) for s in stats[region]
    ]
    assert all(p > 0 for p in percents) or all(p < 0 for p in percents)
    low, high = sorted(abs(p) for p in percents)
    direction = "high" if percents[0] > 0 else "low"
    assert f"{low}-{high}% {direction} in {_REGIONS[region]}" in _CAVEAT


@pytest.mark.integration
def test_the_caveat_states_how_often_the_dry_month_count_changed(stats):
    every = [s for region in stats.values() for s in region]
    shares = [round(100 * s["share_changed"]) for s in every]
    assert f"{min(shares)}-{max(shares)}% of cells" in _CAVEAT
    assert max(abs(s["mean_change"]) for s in every) < 0.3
    assert "under 0.3 months on average" in _CAVEAT
