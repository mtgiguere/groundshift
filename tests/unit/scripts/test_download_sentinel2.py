from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from scripts.ingest.download_sentinel2 import (
    _all_files_present,
    _expected_filename,
    _ndvi_from_bands,
    download_sentinel2,
)


def _band(value: float) -> xr.DataArray:
    return xr.DataArray(np.full((4, 4), value, dtype="float32"))


def test_ndvi_formula_healthy_vegetation():
    # Typical healthy vegetation: NIR high, Red low → NDVI ≈ 0.6
    # (0.8 - 0.2) / (0.8 + 0.2) = 0.6
    result = _ndvi_from_bands(b4=_band(0.2), b8=_band(0.8))
    assert float(result.mean()) == pytest.approx(0.6, abs=1e-4)


def test_ndvi_is_one_when_pure_nir():
    # B4=0, B8=1 → (1-0)/(1+0) = 1.0
    result = _ndvi_from_bands(b4=_band(0.0), b8=_band(1.0))
    assert float(result.mean()) == pytest.approx(1.0, abs=1e-4)


def test_ndvi_is_minus_one_when_pure_red():
    # B4=1, B8=0 → (0-1)/(0+1) = -1.0
    result = _ndvi_from_bands(b4=_band(1.0), b8=_band(0.0))
    assert float(result.mean()) == pytest.approx(-1.0, abs=1e-4)


def test_ndvi_is_zero_when_bands_equal():
    # B4=B8 → (x-x)/(x+x) = 0
    result = _ndvi_from_bands(b4=_band(0.5), b8=_band(0.5))
    assert float(result.mean()) == pytest.approx(0.0, abs=1e-4)


def test_ndvi_output_is_dataarray():
    result = _ndvi_from_bands(b4=_band(0.2), b8=_band(0.8))
    assert isinstance(result, xr.DataArray)


def test_the_file_names_its_region():
    # One file for every region meant a second region's download was skipped as
    # "already present", and the first region's NDVI read for the second.
    assert _expected_filename("ethiopia") == "sentinel2_ndvi_ethiopia.tif"
    assert _expected_filename("ethiopia") != _expected_filename("colombia")


def test_the_source_reads_the_file_the_download_writes(tmp_path: Path):
    from groundshift.core.imagery.sentinel2_source import Sentinel2Source

    source = Sentinel2Source(tmp_path, "colombia")
    assert source.path("ndvi") == tmp_path / _expected_filename("colombia")


def test_a_region_is_present_only_with_its_own_file(tmp_path: Path):
    (tmp_path / _expected_filename("ethiopia")).touch()
    assert _all_files_present(tmp_path, "ethiopia")
    assert not _all_files_present(tmp_path, "colombia")


def _fake_catalog(monkeypatch):
    """pystac_client and stackstac stand-ins: the catalog finds one scene and
    stack() records how it was called, then stops the download there."""
    import sys
    import types

    class StopDownloadError(Exception):
        pass

    calls = {}

    def stack(items, **kwargs):
        calls.update(kwargs)
        raise StopDownloadError

    search = types.SimpleNamespace(items=lambda: [object()])
    catalog = types.SimpleNamespace(search=lambda **kwargs: search)
    monkeypatch.setitem(
        sys.modules,
        "pystac_client",
        types.SimpleNamespace(Client=types.SimpleNamespace(open=lambda url: catalog)),
    )
    monkeypatch.setitem(sys.modules, "stackstac", types.SimpleNamespace(stack=stack))
    return StopDownloadError, calls


def test_scenes_are_stacked_at_a_tenth_of_a_degree_as_reflectance(monkeypatch, tmp_path: Path):
    # Earth Search v1 names Sentinel-2's bands red and nir (B04, B08); it has no
    # B04 asset. Its scenes are in UTM, so resolution=0.1 without an EPSG code
    # meant 0.1 m, and its bands carry scale 0.0001 and offset -0.1 (raster:bands).
    stop, calls = _fake_catalog(monkeypatch)
    with pytest.raises(stop):
        download_sentinel2("ethiopia", dest_dir=tmp_path)
    assert calls["assets"] == ["red", "nir"]
    assert (calls["epsg"], calls["resolution"], calls["rescale"]) == (4326, 0.1, True)
