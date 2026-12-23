"""The Hargreaves caveat's figures, rerun: scripts/check_et0.py on real data.

The caveat printed with every result that reads Hargreaves ET0 states how far
it ran from FAO-56 Penman-Monteith (as a run computes it, wind read at the
height climate_variables.yaml states) in each region and how often that
changed the dry-month count. This reruns the check and fails if the caveat no
longer says what the data show.

Requires WorldClim 10′ monthly normals with srad, wind and vapr
(python scripts/ingest/download_worldclim.py); skipped when they are missing.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.et0 import Et0Setting
from scripts.check_et0 import input_filenames, region_stats, wind_height_m

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
_REGIONS = {"ethiopia": "Ethiopia", "colombia": "Colombia", "central_america": "Central America"}
_CAVEAT = Et0Setting("hargreaves", None).caveat()


@pytest.fixture(scope="module")
def stats():
    if not all((_DIR / name).exists() for name in input_filenames()):
        pytest.skip("WorldClim inputs missing — run python scripts/ingest/download_worldclim.py")
    height = wind_height_m(None)
    return {region: region_stats(region, _DIR, height) for region in _REGIONS}


@pytest.mark.integration
@pytest.mark.parametrize("region", list(_REGIONS))
def test_the_caveat_states_how_far_hargreaves_ran_in_each_region(stats, region):
    s = stats[region]
    percent = round(100 * (s["hargreaves_mm"] / s["penman_monteith_mm"] - 1))
    direction = "high" if percent > 0 else "low"
    assert f"{abs(percent)}% {direction} in {_REGIONS[region]}" in _CAVEAT


@pytest.mark.integration
def test_the_caveat_states_how_often_the_dry_month_count_changed(stats):
    shares = [round(100 * s["share_changed"]) for s in stats.values()]
    assert f"{min(shares)}-{max(shares)}% of cells" in _CAVEAT
    assert max(abs(s["mean_change"]) for s in stats.values()) < 0.3
    assert "under 0.3 months on average" in _CAVEAT
