"""The 'found on land' ranges behind unusual-value caveats match WorldClim itself.

caveats.OBSERVED_RANGES states the range each variable takes on land, 60°S to
84°N, in WorldClim 2.1's 1970-2000 normals at 10′; this keeps that true.

Requires the WorldClim 10′ monthly normals and elevation
(python scripts/ingest/download_worldclim.py); skipped when they are missing.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from groundshift.core.envelope.calculators import load_calculators, load_et0
from groundshift.core.envelope.caveats import OBSERVED_RANGES
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange
from scripts.check_et0 import input_filenames

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
_LAND = BoundingBox(min_lon=-180.0, min_lat=-60.0, max_lon=180.0, max_lat=84.0)
_TIME_RANGE = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))


@pytest.fixture(scope="module")
def source():
    if not all((_DIR / name).exists() for name in input_filenames()):
        pytest.skip(
            "WorldClim normals missing (ET0 reads radiation, wind and vapour pressure too) — "
            "run download_worldclim.py"
        )
    return MonthlyClimateSource(
        WorldClimNormalsProvider(_DIR),
        static=WorldClimElevationSource(_DIR),
        calculators=load_calculators(),
        et0=load_et0().worldclim(_DIR),
    )


@pytest.mark.integration
@pytest.mark.parametrize("variable", sorted(OBSERVED_RANGES))
def test_observed_range_matches_worldclim(source, variable):
    values = source.fetch(variable, _LAND, _TIME_RANGE).values
    low, high = OBSERVED_RANGES[variable]
    assert float(np.nanmin(values)) == pytest.approx(low, abs=0.05)
    assert float(np.nanmax(values)) == pytest.approx(high, abs=0.05)
