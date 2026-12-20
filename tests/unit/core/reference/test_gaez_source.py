from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.models.bounding_box import BoundingBox

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)

# GAEZ v5 file name for the 1981–2000 AgERA5 baseline, low input, rain-fed.
# The file name is FAO's own, so ingest can copy files from the bucket unchanged.
COFFEE_BASELINE = "GAEZ-V5.RES05-SXX.HP8100.AGERA5.HIST.COF.LRLM.tif"


GAEZ_NODATA = -9


def _write_gaez_tif(path: Path, values: np.ndarray) -> None:
    """Write an int16 GAEZ-style raster covering lon 30–50, lat -5–20."""
    height, width = values.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="int16",
        crs=CRS.from_epsg(4326),
        transform=from_bounds(30.0, -5.0, 50.0, 20.0, width, height),
        nodata=GAEZ_NODATA,
    ) as dst:
        dst.write(values.astype("int16")[np.newaxis, :, :])


def _make_source(base_dir: Path):
    from groundshift.core.reference.gaez_source import GaezSource

    return GaezSource(base_dir)


def test_fetch_missing_file_raises_file_not_found_naming_the_file(tmp_path):
    source = _make_source(tmp_path)
    with pytest.raises(FileNotFoundError, match="COF"):
        source.fetch("COF", REGION)


def test_fetch_clips_to_region(tmp_path):
    _write_gaez_tif(tmp_path / COFFEE_BASELINE, np.full((25, 20), 5000))
    result = _make_source(tmp_path).fetch("COF", REGION)
    assert float(result.x.min()) >= REGION.min_lon
    assert float(result.x.max()) <= REGION.max_lon
    assert float(result.y.min()) >= REGION.min_lat
    assert float(result.y.max()) <= REGION.max_lat


def test_fetch_rescales_index_from_0_10000_to_0_1(tmp_path):
    # GAEZ v5 stores the suitability index as int16 in 0–10000. Groundshift
    # scores are 0–1, so the source divides by 10000: 7500 → 0.75.
    _write_gaez_tif(tmp_path / COFFEE_BASELINE, np.full((25, 20), 7500))
    result = _make_source(tmp_path).fetch("COF", REGION)
    assert float(result.max()) == pytest.approx(0.75)
    assert float(result.min()) == pytest.approx(0.75)


def test_fetch_turns_gaez_nodata_into_nan(tmp_path):
    # -9 is GAEZ's nodata (ocean, no data). Left as a number it would become
    # -0.0009 after rescaling and silently drag every statistic down.
    values = np.full((25, 20), 2000)
    values[:, :10] = GAEZ_NODATA
    _write_gaez_tif(tmp_path / COFFEE_BASELINE, values)
    result = _make_source(tmp_path).fetch("COF", REGION)
    finite = result.values[~np.isnan(result.values)]
    assert np.isnan(result.values).any()
    assert finite.min() == pytest.approx(0.2)


def test_settings_select_the_matching_gaez_file(tmp_path):
    # Each setting is one of GAEZ's own file-name dimensions, so a future
    # projection is a settings change, not new code: here 2041–2060, ensemble
    # mean, SSP5-8.5, high input rain-fed.
    from groundshift.core.reference.gaez_source import GaezSource

    name = "GAEZ-V5.RES05-SXX.FP4160.ENSEMBLE.SSP585.COF.HRLM.tif"
    _write_gaez_tif(tmp_path / name, np.full((25, 20), 4000))
    source = GaezSource(
        tmp_path, period="FP4160", climate="ENSEMBLE", scenario="SSP585", management="HRLM"
    )
    assert float(source.fetch("COF", REGION).mean()) == pytest.approx(0.4)


def test_missing_file_error_is_gaez_specific_but_still_a_file_not_found_error(tmp_path):
    # Callers such as the CLI can tell missing GAEZ data from a missing climate
    # file and point to the right ingest script.
    from groundshift.core.reference.gaez_source import GaezDataNotFoundError

    with pytest.raises(GaezDataNotFoundError):
        _make_source(tmp_path).fetch("COF", REGION)
    assert issubclass(GaezDataNotFoundError, FileNotFoundError)


def test_filename_is_the_gaez_file_the_source_reads(tmp_path):
    # Ingest asks the source for file names, so the two cannot drift apart.
    assert _make_source(tmp_path).filename("COF") == COFFEE_BASELINE


def test_the_climate_only_layer_is_read_from_its_own_mapset(tmp_path):
    # GAEZ v5's agro-climatic module (RES02) publishes FC0, the combined
    # temperature, moisture and agro-climatic constraint factor, 0-10000 like
    # the suitability index, under 4-letter crop codes.
    from groundshift.core.reference.gaez_source import CLIMATE_ONLY, GaezSource

    name = "GAEZ-V5.RES02-FC0.HP8100.AGERA5.HIST.WHEA.LRLM.tif"
    _write_gaez_tif(tmp_path / name, np.full((25, 20), 6000))
    source = GaezSource(tmp_path, mapset=CLIMATE_ONLY)
    assert source.filename("WHEA") == name
    assert float(source.fetch("WHEA", REGION).mean()) == pytest.approx(0.6)


def test_the_default_mapset_is_the_suitability_index(tmp_path):
    from groundshift.core.reference.gaez_source import SUITABILITY, GaezSource

    assert SUITABILITY == "RES05-SXX"
    assert GaezSource(tmp_path).filename("COF") == GaezSource(
        tmp_path, mapset=SUITABILITY
    ).filename("COF")
