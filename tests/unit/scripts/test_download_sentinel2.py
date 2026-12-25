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


ETHIOPIA = [33.0, 3.0, 48.0, 15.0]


class _Catalog:
    """Earth Search and the scene reader stood in: the search finds the scenes
    given, and reading a scene returns its red and nir, {(row, col): (red, nir)},
    on Ethiopia's cells. Scenes named in elsewhere link to the requester-pays JP2
    bucket, as a few re-catalogued ones do; reading a scene named in missing gets
    a 404, as from a file the store does not hold."""

    def __init__(self, monkeypatch, scenes, elsewhere=(), missing=()):
        import sys
        import types

        from groundshift.core.imagery import scene_reader

        self.scenes, self.opened, self.searches, self.reads = scenes, [], [], []
        self.elsewhere, self.missing = elsewhere, missing
        client = types.SimpleNamespace(open=self._open)
        monkeypatch.setitem(sys.modules, "pystac_client", types.SimpleNamespace(Client=client))
        monkeypatch.setattr(scene_reader, "read_scene", self._read)

    def _open(self, url):
        import types

        self.opened.append(url)
        return types.SimpleNamespace(search=self._search)

    def _search(self, **kwargs):
        import types

        self.searches.append(kwargs)
        items = [
            types.SimpleNamespace(
                id=scene,
                assets={
                    key: types.SimpleNamespace(
                        href=f"s3://sentinel-s2-l2a/{scene}/{band}.jp2"
                        if scene in self.elsewhere
                        else f"https://sentinel-cogs/{scene}/{band}.tif"
                    )
                    for key, band in (("red", "B04"), ("nir", "B08"), ("scl", "SCL"))
                },
            )
            for scene in self.scenes
        ]
        return types.SimpleNamespace(items=lambda: iter(items))

    def _read(self, hrefs, product, transform, shape):
        self.reads.append((hrefs, product))
        scene = hrefs["red"].split("/")[-2]
        if scene in self.missing:
            import rasterio.errors

            raise rasterio.errors.RasterioIOError("HTTP response code: 404")
        red, nir = np.full(shape, np.nan), np.full(shape, np.nan)
        for (row, col), (r, n) in self.scenes[scene].items():
            red[row, col], nir[row, col] = r, n
        return {"red": red, "nir": nir}


def _written(tmp_path):
    import rioxarray  # noqa: F401

    with xr.open_dataarray(tmp_path / _expected_filename("ethiopia"), engine="rasterio") as opened:
        return opened.squeeze("band", drop=True).load()


class TestTheDownload:
    SCENES = {
        "s1": {(0, 0): (0.1, 0.5), (0, 1): (0.1, 0.3)},
        "s2": {(0, 0): (0.2, 0.6)},
        "s3": {(0, 0): (0.9, 0.9)},  # a cloud the mask missed: the median sets it aside
    }

    def test_scenes_are_found_on_earth_search_under_the_cloud_limit(self, monkeypatch, tmp_path):
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path, year=2023, max_cloud_cover=20.0)
        assert catalog.opened == ["https://earth-search.aws.element84.com/v1"]
        assert catalog.searches == [
            {
                "collections": ["sentinel-2-l2a"],
                "bbox": ETHIOPIA,
                "datetime": "2023-01-01/2023-12-31",
                "query": {"eo:cloud_cover": {"lt": 20.0}},
            }
        ]

    def test_each_scene_is_read_from_its_red_nir_and_scene_classification(
        self, monkeypatch, tmp_path
    ):
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        hrefs, product = catalog.reads[0]
        assert set(hrefs) == {"red", "nir", "scl"}
        assert dict(product.bands) == {"red": "red", "nir": "nir"}
        assert product.quality == "scl"
        assert len(catalog.reads) == 3

    def test_reflectance_is_the_number_over_ten_thousand(self, monkeypatch, tmp_path):
        # Earth Search's items give an offset of -0.1 (ESA's -1000 from 2022), but
        # its pixels have it applied already: applied again, cells read NDVI 1.39.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        product = catalog.reads[0][1]
        assert (product.scale, product.offset) == (1e-4, 0.0)

    def test_vegetation_bare_ground_and_water_are_clear(self, monkeypatch, tmp_path):
        # ESA's scene classes 0-11: no data, saturated, cast shadows, cloud
        # shadows, vegetation, not vegetated, water, unclassified, cloud medium,
        # cloud high, thin cirrus, snow or ice.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        clear = catalog.reads[0][1].clear(np.arange(12))
        assert np.flatnonzero(clear).tolist() == [4, 5, 6]

    def test_bands_and_scene_classes_are_read_on_the_same_160_m_pixels(self, monkeypatch, tmp_path):
        # Measured against full-resolution masking: scripts/check_imagery_mask.py.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        product = catalog.reads[0][1]
        assert product.band_overview * 10 == product.quality_overview * 20 == 160
        assert product.grow == 0

    def test_ndvi_is_from_each_cells_median_red_and_nir(self, monkeypatch, tmp_path):
        from groundshift.core.imagery.scene_reader import cell_centres

        _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        written = _written(tmp_path)
        y, x = cell_centres(ETHIOPIA)
        np.testing.assert_allclose(written.y, y)
        np.testing.assert_allclose(written.x, x)
        assert written.rio.crs.to_epsg() == 4326
        # Medians red 0.2, nir 0.6: NDVI 0.5; the second cell, seen once, 0.5.
        np.testing.assert_allclose(written.values[0, :2], [0.5, 0.5], rtol=1e-6)
        assert int(written.notnull().sum()) == 2

    def test_ndvi_beyond_minus_one_to_one_is_refused(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, {"s1": {(0, 0): (-0.05, 0.3)}})
        with pytest.raises(ValueError, match="NDVI"):
            download_sentinel2("ethiopia", dest_dir=tmp_path)
        assert not (tmp_path / _expected_filename("ethiopia")).exists()

    def test_no_scene_stops_the_download(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, {})
        with pytest.raises(RuntimeError, match="No Sentinel-2 scenes"):
            download_sentinel2("ethiopia", dest_dir=tmp_path)

    def test_the_file_records_how_it_was_made(self, monkeypatch, tmp_path):
        import rasterio

        _Catalog(monkeypatch, self.SCENES)
        download_sentinel2("ethiopia", dest_dir=tmp_path, year=2023, max_cloud_cover=20.0)
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert tags["catalog"] == "https://earth-search.aws.element84.com/v1 sentinel-2-l2a"
        assert (tags["year"], tags["max_cloud_cover"], tags["scenes"]) == ("2023", "20.0", "3")
        assert "4, 5, 6" in tags["clear"]
        assert "median" in tags["composite"]
        assert tags["set_aside"].startswith("0 scenes")
        assert tags["missing"].startswith("0 scenes")
        assert "Contains modified Copernicus Sentinel data 2023" in tags["attribution"]

    def test_a_scene_the_store_does_not_hold_is_left_out_and_named(self, monkeypatch, tmp_path):
        import rasterio

        _Catalog(monkeypatch, {**self.SCENES, "s4": {}}, missing=("s4",))
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert tags["scenes"] == "3"
        assert tags["missing"].startswith("1 scene ") and "s4" in tags["missing"]

    def test_scenes_linked_elsewhere_than_https_are_set_aside_and_counted(
        self, monkeypatch, tmp_path
    ):
        catalog = _Catalog(monkeypatch, {**self.SCENES, "s4": {}}, elsewhere=("s4",))
        download_sentinel2("ethiopia", dest_dir=tmp_path)
        assert sorted(hrefs["red"].split("/")[-2] for hrefs, _ in catalog.reads) == [
            "s1",
            "s2",
            "s3",
        ]
        import rasterio

        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert tags["scenes"] == "3"
        assert tags["set_aside"].startswith("1 scene ")
        assert "s4" in tags["set_aside"]


def test_the_script_brings_its_own_geotiff_writer():
    # The tests import rioxarray, which gives xarray its .rio writer; the script
    # did not, so a real run failed at the end, after reading every scene.
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, scripts.ingest.download_sentinel2; print('rioxarray' in sys.modules)"
    root = Path(__file__).parents[3]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.stdout.strip() == "True", out.stderr
