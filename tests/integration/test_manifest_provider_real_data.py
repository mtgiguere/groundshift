"""Own data on a finer grid reproduces WorldClim exactly when it carries the same values.

WorldClim's own 10′ normals, split 4 × 4 into 2.5′ cells and described by a
manifest, must average back to exactly WorldClim's values on WorldClim's grid,
so that any difference a real organisation's data makes is its own.

Requires the WorldClim 10′ monthly normals and elevation
(python scripts/ingest/download_worldclim.py); skipped when they are missing.
"""

from pathlib import Path

import numpy as np
import pytest
import rioxarray
from affine import Affine

from groundshift.core.envelope.calculators import load_calculators, load_et0
from groundshift.core.envelope.manifest_provider import ManifestProvider
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.models.bounding_box import BoundingBox
from scripts.check_et0 import input_filenames

_DIR = Path(__file__).parents[2] / "data" / "worldclim" / "10m"
# Ethiopian highlands and rift: steep terrain, where misalignment would show.
_REGION = BoundingBox(min_lon=36.0, min_lat=6.0, max_lon=40.0, max_lat=10.0)

_MANIFEST = """\
dataset: WorldClim normals split 4 x 4
period: 1970-2000
citation: test
files:
  tmin: tmin_{month}.tif
  tmax: tmax_{month}.tif
  prec: prec_{month}.tif
units:
  temperature: degC
  precipitation: mm/month
"""


def _split(source: Path, target: Path) -> None:
    da = rioxarray.open_rasterio(source, masked=True)
    da = da.rio.clip_box(minx=35.0, miny=5.0, maxx=41.0, maxy=11.0).astype("float32")
    t = da.rio.transform()
    fine = da.isel(
        y=np.repeat(np.arange(da.sizes["y"]), 4), x=np.repeat(np.arange(da.sizes["x"]), 4)
    )
    fine = fine.assign_coords(
        x=t.c + (np.arange(fine.sizes["x"]) + 0.5) * t.a / 4,
        y=t.f + (np.arange(fine.sizes["y"]) + 0.5) * t.e / 4,
    )
    fine = fine.rio.write_transform(Affine(t.a / 4, 0, t.c, 0, t.e / 4, t.f))
    fine.rio.write_nodata(np.nan, encoded=True).rio.to_raster(target)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    if not all((_DIR / name).exists() for name in input_filenames()):
        pytest.skip(
            "WorldClim normals missing (ET0 reads radiation, wind and vapour pressure too) — "
            "run download_worldclim.py"
        )
    org = tmp_path_factory.mktemp("org")
    for variable in ("tmin", "tmax", "prec"):
        for month in range(1, 13):
            _split(
                _DIR / f"wc2.1_10m_{variable}_{month:02d}.tif", org / f"{variable}_{month:02d}.tif"
            )
    (org / "manifest.yaml").write_text(_MANIFEST, encoding="utf-8")
    elevation = WorldClimElevationSource(_DIR)
    calculators = load_calculators()
    et0 = load_et0().worldclim(_DIR)
    worldclim = MonthlyClimateSource(
        WorldClimNormalsProvider(_DIR), static=elevation, calculators=calculators, et0=et0
    )
    own = MonthlyClimateSource(
        ManifestProvider(org / "manifest.yaml", grid=elevation),
        static=elevation,
        calculators=calculators,
        et0=et0,
    )
    return worldclim, own


@pytest.mark.integration
@pytest.mark.parametrize(
    "variable",
    ["mean_annual_temp_c", "warmest_quarter_temp_c", "annual_precipitation_mm", "dry_months"],
)
def test_split_normals_average_back_to_worldclim_exactly(sources, variable):
    worldclim, own = sources
    expected = worldclim.fetch(variable, _REGION, None)
    got = own.fetch(variable, _REGION, None)
    np.testing.assert_array_equal(got.x, expected.x)
    np.testing.assert_array_equal(got.y, expected.y)
    assert int(np.isfinite(expected.values).sum()) > 400
    np.testing.assert_allclose(got.values, expected.values, atol=1e-4, equal_nan=True)
