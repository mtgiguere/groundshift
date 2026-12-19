"""
Projections computed from WorldClim's monthly CMIP6 files reproduce WorldClim's
own future bioclim layers, on real data.

WorldClimFutureSource computes variables from each model's monthly projections
with the same calculators as the baseline. WorldClim publishes the same
variables ready-made (wc2.1_10m_bioc_*), rounded to 0.1, so the two must agree
to within half of that rounding step. Any larger difference means the monthly
files were read wrongly (band order, period, model).

Requires, for each model and period checked, the monthly files
(download_worldclim_future.py) and WorldClim's bioc file for comparison;
skipped when either is missing.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import rioxarray

from groundshift.core.envelope.monthly import BIOCLIM
from groundshift.core.envelope.worldclim_future_source import (
    WorldClimFutureSource,
    period_label,
)
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

_ROOT = Path(__file__).parents[2]
_FUTURE_DIR = _ROOT / "data" / "worldclim" / "future"
_BASELINE_DIR = _ROOT / "data" / "worldclim" / "10m"

_BIOCLIM_BAND = {
    "mean_annual_temp_c": 1,
    "warmest_month_max_temp_c": 5,
    "coldest_month_min_temp_c": 6,
    "warmest_quarter_temp_c": 10,
    "annual_precipitation_mm": 12,
}
# WorldClim rounds its bioc layers to 0.1: half a step, plus float32 slack.
_ROUNDING = 0.05 + 1e-3

_CASES = [("MRI-ESM2-0", "ssp585", 2060), ("UKESM1-0-LL", "ssp245", 2100)]
_REGIONS = {
    "east_africa": BoundingBox(min_lon=29.0, min_lat=-10.0, max_lon=48.0, max_lat=15.0),
    "southern_brazil": BoundingBox(min_lon=-55.0, min_lat=-30.0, max_lon=-40.0, max_lat=-15.0),
}


@pytest.mark.integration
@pytest.mark.parametrize("region", sorted(_REGIONS))
@pytest.mark.parametrize("variable", sorted(BIOCLIM))
@pytest.mark.parametrize("gcm,scenario,horizon", _CASES)
def test_monthly_projection_matches_worldclims_bioc(gcm, scenario, horizon, variable, region):
    source = WorldClimFutureSource(_FUTURE_DIR, _BASELINE_DIR, gcms=[gcm])
    bioc = _FUTURE_DIR / f"wc2.1_10m_bioc_{gcm}_{scenario}_{period_label(horizon)}.tif"
    monthly = [_FUTURE_DIR / n for n in source.filenames(gcm, scenario, horizon)]
    if not bioc.exists() or not all(f.exists() for f in monthly):
        pytest.skip(f"{gcm} {scenario} {horizon}: monthly or bioc file missing")

    bbox = _REGIONS[region]
    time_range = TimeRange(
        start=datetime(2015, 1, 1),
        end=datetime(2100, 12, 31),
        scenario=scenario,
        horizon_year=horizon,
    )
    ours = source.fetch(variable, bbox, time_range).values
    theirs = (
        rioxarray.open_rasterio(bioc, masked=True)
        .sel(band=_BIOCLIM_BAND[variable])
        .rio.clip_box(minx=bbox.min_lon, miny=bbox.min_lat, maxx=bbox.max_lon, maxy=bbox.max_lat)
        .values
    )
    land = ~np.isnan(ours) & ~np.isnan(theirs)
    assert land.sum() > 1000
    assert (np.isnan(ours) == np.isnan(theirs)).all()
    np.testing.assert_allclose(ours[land], theirs[land], atol=_ROUNDING, rtol=0)
