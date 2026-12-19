"""
The monthly pipeline reproduces WorldClim's published bioclim layers on real data.

MonthlyClimateSource computes climate variables from any monthly dataset. Before
it serves a recent baseline or an organisation's own data, it must give exactly
WorldClim's answer from WorldClim's own monthly normals; any difference means a
definition has been misread.

Requires the WorldClim 10′ files (python scripts/ingest/download_worldclim.py);
skipped when they are missing.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from groundshift.core.envelope.monthly import BIOCLIM
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
_TIME_RANGE = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))

# Both hemispheres, so the warmest quarter wraps December-January somewhere.
_REGIONS = {
    "east_africa": BoundingBox(min_lon=29.0, min_lat=-10.0, max_lon=48.0, max_lat=15.0),
    "southern_brazil": BoundingBox(min_lon=-55.0, min_lat=-30.0, max_lon=-40.0, max_lat=-15.0),
}


@pytest.fixture(scope="module")
def sources():
    if (
        not (_DIR / "wc2.1_10m_tmin_01.tif").exists()
        or not (_DIR / "wc2.1_10m_bio_10.tif").exists()
    ):
        pytest.skip("WorldClim monthly or bioclim files missing — run download_worldclim.py")
    return MonthlyClimateSource(WorldClimNormalsProvider(_DIR)), WorldClimSource(_DIR)


@pytest.mark.integration
@pytest.mark.parametrize("region", sorted(_REGIONS))
@pytest.mark.parametrize("variable", sorted(BIOCLIM))
def test_matches_published_bioclim(sources, variable, region):
    monthly, published = sources
    ours = monthly.fetch(variable, _REGIONS[region], _TIME_RANGE).values
    theirs = published.fetch(variable, _REGIONS[region], _TIME_RANGE).values
    land = ~np.isnan(ours) & (theirs > -1e30)  # WorldClimSource keeps raw fill values
    assert land.sum() > 1000
    np.testing.assert_allclose(ours[land], theirs[land], atol=1e-3)
