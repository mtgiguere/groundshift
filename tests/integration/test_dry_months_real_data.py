"""Dry months on real WorldClim normals: defined everywhere, and the right seasons.

A month is dry when rainfall is below half of Hargreaves ET0 (climate_variables.yaml).
The places below have well-known rainfall regimes; a sign or latitude error in
the radiation, or a month misaligned with its rainfall, breaks them.

Requires the WorldClim 10′ monthly normals (python scripts/ingest/download_worldclim.py);
skipped when they are missing.
"""

from pathlib import Path

import numpy as np
import pytest

from groundshift.core.envelope.calculators import load_calculators
from groundshift.core.envelope.water_balance import monthly_et0
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.models.bounding_box import BoundingBox

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
_EAST_AFRICA = BoundingBox(min_lon=29.0, min_lat=-12.0, max_lon=48.0, max_lat=15.0)


@pytest.fixture(scope="module")
def climate():
    if not (_DIR / "wc2.1_10m_prec_01.tif").exists():
        pytest.skip("WorldClim monthly normals missing — run download_worldclim.py")
    return WorldClimNormalsProvider(_DIR).monthly(_EAST_AFRICA, None)


def _moist_months(climate, lat, lon) -> list[int]:
    et0 = monthly_et0(climate).sel(y=lat, x=lon, method="nearest").values
    prec = climate.prec.sel(y=lat, x=lon, method="nearest").values
    return [m for m in range(1, 13) if prec[m - 1] >= 0.5 * et0[m - 1]]


@pytest.mark.integration
def test_every_land_cell_has_a_whole_number_of_dry_months(climate):
    dry = load_calculators()["dry_months"].compute(climate).values
    land = np.isfinite(climate.prec.values).all(axis=0)
    assert land.sum() > 10000
    assert np.isfinite(dry[land]).all()
    assert set(np.unique(dry[land])) <= set(range(13))


@pytest.mark.integration
def test_the_afar_lowlands_are_dry_all_year(climate):
    assert _moist_months(climate, 11.79, 41.0) == []


@pytest.mark.integration
def test_the_northern_ethiopian_highlands_are_moist_only_in_the_kiremt_rains(climate):
    # Mekelle: the June-September rains, peaking July-August.
    moist = _moist_months(climate, 13.5, 39.47)
    assert moist and set(moist) <= {6, 7, 8, 9}


@pytest.mark.integration
def test_southwest_ethiopia_has_a_long_wet_season(climate):
    # Jimma: rains from March to October.
    assert {4, 5, 6, 7, 8, 9} <= set(_moist_months(climate, 7.67, 36.83))


@pytest.mark.integration
def test_the_southern_hemisphere_has_its_rains_in_its_own_summer(climate):
    # Southern Tanzania (Songea): rains December-April, dry June-October.
    moist = set(_moist_months(climate, -10.68, 35.65))
    assert {1, 2, 3} <= moist
    assert not moist & {6, 7, 8, 9}
