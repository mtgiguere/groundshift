import numpy as np
import pytest
import xarray as xr

from scripts.ingest.download_landsat import (
    _all_files_present,
    _compute_ndvi,
    _compute_trend,
    _expected_filename,
    download_landsat,
)


def _da(values) -> xr.DataArray:
    return xr.DataArray(np.array(values, dtype=float))


class TestExpectedFilename:
    def test_returns_string(self):
        assert isinstance(_expected_filename("ethiopia"), str)

    def test_contains_region(self):
        assert "ethiopia" in _expected_filename("ethiopia")

    def test_is_tif(self):
        assert _expected_filename("ethiopia").endswith(".tif")

    def test_differs_by_region(self):
        assert _expected_filename("ethiopia") != _expected_filename("colombia")


class TestAllFilesPresent:
    def test_returns_false_when_dir_empty(self, tmp_path):
        assert _all_files_present(tmp_path, "ethiopia") is False

    def test_returns_true_when_file_exists(self, tmp_path):
        (tmp_path / _expected_filename("ethiopia")).touch()
        assert _all_files_present(tmp_path, "ethiopia") is True


class TestComputeNdvi:
    def test_returns_dataarray(self):
        red = _da([[0.1, 0.2]])
        nir = _da([[0.4, 0.5]])
        result = _compute_ndvi(red, nir)
        assert isinstance(result, xr.DataArray)

    def test_formula_is_correct(self):
        # NDVI = (NIR - Red) / (NIR + Red)
        red = _da([[0.1]])
        nir = _da([[0.3]])
        result = _compute_ndvi(red, nir)
        expected = (0.3 - 0.1) / (0.3 + 0.1)
        assert float(result.values[0, 0]) == pytest.approx(expected)

    def test_values_in_range(self):
        red = _da([[0.05, 0.2], [0.15, 0.3]])
        nir = _da([[0.35, 0.1], [0.45, 0.25]])
        result = _compute_ndvi(red, nir)
        assert float(result.min()) >= -1.0
        assert float(result.max()) <= 1.0


class TestComputeTrend:
    def test_returns_dataarray(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((2, 2), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        result = _compute_trend(ndvi)
        assert isinstance(result, xr.DataArray)

    def test_positive_trend_for_increasing_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) > 0

    def test_negative_trend_for_declining_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.6 - i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) < 0

    def test_slope_magnitude_is_correct(self):
        # Perfect linear increase of 0.01 NDVI/year
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) == pytest.approx(0.01, abs=1e-6)


class TestComputeTrendWithMissingYears:
    # The slope summed ndvi x (year - mean year) over all years: a year with no
    # clear scene counted as NDVI 0, and the years were centred on all of them.
    def test_a_missing_year_is_left_out_not_counted_as_zero(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        values = np.array([0.40, np.nan, 0.42, 0.43, 0.44])
        ndvi = xr.DataArray(
            values.reshape(5, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        seen = np.isfinite(values)
        expected = np.polyfit(years[seen], values[seen], 1)[0]
        assert float(_compute_trend(ndvi).values[0, 0]) == pytest.approx(expected)

    def test_each_pixel_is_fitted_on_its_own_years(self):
        years = np.array([2010, 2011, 2012, 2013, 2014, 2015])
        a = np.array([0.30, 0.35, np.nan, 0.31, np.nan, 0.40])
        b = np.array([np.nan, 0.60, 0.58, 0.55, 0.57, np.nan])
        ndvi = xr.DataArray(
            np.stack([a, b], axis=1).reshape(6, 1, 2),
            dims=["time", "y", "x"],
            coords={"time": years},
        )
        slope = _compute_trend(ndvi).values[0]
        for got, values in zip(slope, (a, b), strict=True):
            seen = np.isfinite(values)
            assert got == pytest.approx(np.polyfit(years[seen], values[seen], 1)[0])

    def test_a_pixel_seen_in_fewer_than_two_years_has_no_trend(self):
        years = np.array([2010, 2011, 2012])
        values = np.array([np.nan, 0.5, np.nan])
        ndvi = xr.DataArray(
            values.reshape(3, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        assert np.isnan(_compute_trend(ndvi).values[0, 0])


def test_the_source_reads_the_file_the_download_writes(tmp_path):
    # The download wrote landsat_ndvi_trend_{region}.tif and the source read
    # landsat_ndvi_trend.tif, so a downloaded trend was never found.
    from groundshift.core.imagery.landsat_source import LandsatSource

    source = LandsatSource(tmp_path, "ethiopia")
    assert source.path("ndvi_trend") == tmp_path / _expected_filename("ethiopia")


ETHIOPIA = [33.0, 3.0, 48.0, 15.0]


class _Catalog:
    """Planetary Computer and the scene reader stood in. scenes maps a year to its
    scenes, {scene id: {(row, col): (red, nir)}} on Ethiopia's cells; a search for
    another year finds nothing. Scenes named in elsewhere link to an s3:// bucket;
    platforms names a scene's satellite (else Landsat 8 after 2012, Landsat 5 before);
    reading a scene named in missing gets a 404."""

    def __init__(
        self, monkeypatch, scenes, expires_in=3600.0, elsewhere=(), platforms=None, missing=()
    ):
        import sys
        import time
        import types

        from groundshift.core.imagery import scene_reader
        from scripts.ingest import download_landsat as module

        self.scenes, self.opened, self.searches, self.reads, self.tokens = scenes, [], [], [], 0
        self.elsewhere = elsewhere
        self.platforms = platforms or {}
        self.missing = missing

        def token():
            self.tokens += 1
            return f"token{self.tokens}", time.time() + expires_in

        client = types.SimpleNamespace(open=self._open)
        monkeypatch.setitem(sys.modules, "pystac_client", types.SimpleNamespace(Client=client))
        monkeypatch.setattr(module, "_fetch_token", token)
        monkeypatch.setattr(scene_reader, "read_scene", self._read)

    def _open(self, url):
        import types

        self.opened.append(url)
        return types.SimpleNamespace(search=self._search)

    def _search(self, **kwargs):
        import types

        self.searches.append(kwargs)
        year = int(kwargs["datetime"][:4])
        base = "https://landsateuwest.blob.core.windows.net/landsat-c2"
        items = [
            types.SimpleNamespace(
                id=scene,
                assets={
                    key: types.SimpleNamespace(
                        href=f"{'s3://usgs-landsat' if scene in self.elsewhere else base}"
                        f"/{year}/{scene}_{key}.TIF"
                    )
                    for key in ("red", "nir08", "qa_pixel")
                },
                properties={
                    "platform": self.platforms.get(
                        scene, "landsat-8" if year > 2012 else "landsat-5"
                    )
                },
            )
            for scene in self.scenes.get(year, {})
        ]
        return types.SimpleNamespace(items=lambda: iter(items))

    def _read(self, hrefs, product, transform, shape):
        self.reads.append((hrefs, product))
        year, name = hrefs["red"].split("?")[0].split("/")[-2:]
        if name.rsplit("_", 1)[0] in self.missing:
            import rasterio.errors

            raise rasterio.errors.RasterioIOError("HTTP response code: 404")
        cells = self.scenes[int(year)][name.rsplit("_", 1)[0]]
        red, nir = np.full(shape, np.nan), np.full(shape, np.nan)
        for (row, col), (r, n) in cells.items():
            red[row, col], nir[row, col] = r, n
        return {"red": red, "nir": nir}


def _written(tmp_path):
    import rioxarray  # noqa: F401

    with xr.open_dataarray(tmp_path / _expected_filename("ethiopia"), engine="rasterio") as opened:
        return opened.squeeze("band", drop=True).load()


def _ndvi(red, nir):
    return (nir - red) / (nir + red)


class TestTheDownload:
    """Earth Search's Landsat links are the USGS requester-pays bucket (s3://usgs-
    landsat), which refuses anonymous reads: the download could not run without an
    AWS account paying for them. Planetary Computer serves the same scenes over
    https once signed with its anonymous token, which lasts about an hour."""

    SCENES = {
        1985: {"a85": {(0, 0): (0.1, 0.2)}},
        1987: {
            "a87": {(0, 0): (0.1, 0.3), (0, 1): (0.1, 0.3)},
            "b87": {(0, 0): (0.2, 0.5)},
            "c87": {(0, 0): (0.3, 0.3)},  # a cloud the mask missed: the median sets it aside
        },
    }

    def test_scenes_come_from_planetary_computer_with_signed_links(self, monkeypatch, tmp_path):
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        assert catalog.opened == ["https://planetarycomputer.microsoft.com/api/stac/v1"]
        for hrefs, _ in catalog.reads:
            assert all(href.endswith("?token1") for href in hrefs.values())
        assert catalog.tokens == 1  # one token while it lasts

    def test_each_year_is_searched_on_its_own_under_the_cloud_limit(self, monkeypatch, tmp_path):
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987, max_cloud_cover=30.0)
        assert [s["datetime"] for s in catalog.searches] == [
            "1985-01-01/1985-12-31",
            "1986-01-01/1986-12-31",
            "1987-01-01/1987-12-31",
        ]
        assert catalog.searches[0]["collections"] == ["landsat-c2-l2"]
        assert catalog.searches[0]["bbox"] == ETHIOPIA
        assert catalog.searches[0]["query"] == {"eo:cloud_cover": {"lt": 30.0}}

    def test_each_scene_is_read_from_its_red_nir08_and_qa_pixel(self, monkeypatch, tmp_path):
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        hrefs, product = catalog.reads[0]
        assert set(hrefs) == {"red", "nir08", "qa_pixel"}
        assert dict(product.bands) == {"red": "red", "nir": "nir08"}
        assert product.quality == "qa_pixel"
        assert len(catalog.reads) == 4

    def test_reflectance_follows_usgs_scale_offset_and_valid_range(self, monkeypatch, tmp_path):
        # USGS, Landsat 8-9 C2 L2 guide (LSDS-1619 v6.0) Table 6-1 and Landsat 4-7
        # (LSDS-1618 v4.0) Table 5-1: scale 0.0000275, offset -0.2, valid 7273-43636.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985)
        product = catalog.reads[0][1]
        assert (product.scale, product.offset) == (2.75e-05, -0.2)
        assert product.valid == (7273, 43636)

    def test_clear_pixels_have_no_fill_cloud_shadow_cirrus_or_snow_flag(
        self, monkeypatch, tmp_path
    ):
        # QA_PIXEL bits (LSDS-1619 Table 6-2, LSDS-1618 Table 5-5): 0 fill, 1 dilated
        # cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow, 6 clear, 7 water. USGS's
        # clear bit is unset over water, which counts as clear here, as Sentinel-2's.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985)
        clear = catalog.reads[0][1].clear
        land, water, tm_land = 21824, 21888, 5440
        assert clear(np.array([land, water, tm_land])).all()
        flagged = [1, land | 1 << 1, land | 1 << 2, land | 1 << 3, land | 1 << 4, land | 1 << 5]
        assert not clear(np.array(flagged)).any()

    def test_bands_and_qa_are_read_on_480_m_pixels(self, monkeypatch, tmp_path):
        # Measured against full-resolution masking: scripts/check_imagery_mask.py.
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985)
        product = catalog.reads[0][1]
        assert product.band_overview * 30 == product.quality_overview * 30 == 480
        assert product.grow == 0

    def test_the_trend_is_each_cells_slope_over_its_years_median_ndvi(self, monkeypatch, tmp_path):
        from groundshift.core.imagery.scene_reader import cell_centres

        _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        written = _written(tmp_path)
        y, x = cell_centres(ETHIOPIA)
        np.testing.assert_allclose(written.y, y)
        np.testing.assert_allclose(written.x, x)
        assert written.rio.crs.to_epsg() == 4326
        # The median of the scenes' NDVI (0.5, 0.43 and 0 for the cloud the mask
        # missed), not the NDVI of the median bands (red 0.2, nir 0.3: 0.2).
        median_1987 = _ndvi(0.2, 0.5)
        expected = (median_1987 - _ndvi(0.1, 0.2)) / 2
        assert float(written.values[0, 0]) == pytest.approx(expected, rel=1e-5)
        assert int(written.notnull().sum()) == 1  # (0, 1) was seen in one year only

    def test_each_year_is_kept_so_a_rerun_reads_only_the_rest(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1986)
        (tmp_path / _expected_filename("ethiopia")).unlink()
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        # 1985 is kept; 1986 found no scene, so it is asked again.
        assert [s["datetime"][:4] for s in catalog.searches] == ["1986", "1987"]
        assert float(_written(tmp_path).values[0, 0]) == pytest.approx(
            (_ndvi(0.2, 0.5) - _ndvi(0.1, 0.2)) / 2, rel=1e-5
        )

    def test_each_years_scenes_are_kept_with_their_sensor(self, monkeypatch, tmp_path):
        # Kept as scenes, not as the year's median, so the sensors can be compared
        # and harmonized without reading them again.
        scenes = {1985: self.SCENES[1985], 2015: {"a15": {(0, 0): (0.1, 0.3), (2, 3): (0.2, 0.3)}}}
        _Catalog(monkeypatch, scenes)
        # TM and OLI with no ETM+ between them: no line could be fitted to join them.
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=2015, harmonize="none")
        with np.load(tmp_path / "years" / "landsat_scenes_ethiopia_2015.npz") as kept:
            order = np.argsort(kept["cells"])
            np.testing.assert_array_equal(kept["cells"][order], [0, 2 * 150 + 3])
            np.testing.assert_allclose(kept["red"][order], [0.1, 0.2])
            np.testing.assert_allclose(kept["nir"][order], [0.3, 0.3])
            assert kept["scene_ids"][kept["scene"]].tolist() == ["a15", "a15"]
            assert kept["platforms"][kept["scene"]].tolist() == ["landsat-8", "landsat-8"]

    def test_a_year_kept_under_other_settings_is_read_again(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985, max_cloud_cover=30.0)
        (tmp_path / _expected_filename("ethiopia")).unlink()
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985, max_cloud_cover=20.0)
        assert [s["datetime"][:4] for s in catalog.searches] == ["1985"]

    def test_ndvi_beyond_minus_one_to_one_is_refused(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, {1985: {"a85": {(0, 0): (-0.05, 0.3)}}})
        with pytest.raises(ValueError, match="NDVI"):
            download_landsat("ethiopia", dest_dir=tmp_path, end_year=1985)
        assert not (tmp_path / _expected_filename("ethiopia")).exists()

    def test_no_scene_in_any_year_stops_the_download(self, monkeypatch, tmp_path):
        _Catalog(monkeypatch, {})
        with pytest.raises(RuntimeError, match="No Landsat scenes"):
            download_landsat("ethiopia", dest_dir=tmp_path, end_year=1986)

    def test_the_file_records_how_it_was_made(self, monkeypatch, tmp_path):
        import rasterio

        _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987, max_cloud_cover=30.0)
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert (
            tags["catalog"] == "https://planetarycomputer.microsoft.com/api/stac/v1 landsat-c2-l2"
        )
        assert (tags["years"], tags["max_cloud_cover"], tags["scenes"]) == (
            "1985-1987",
            "30.0",
            "4",
        )
        assert "bits 0-5" in tags["clear"]
        assert "slope" in tags["composite"]
        assert tags["set_aside"].startswith("0 scenes")
        assert tags["missing"].startswith("0 scenes")
        assert "U.S. Geological Survey" in tags["attribution"]

    def test_a_scene_the_store_does_not_hold_is_left_out_kept_and_named(
        self, monkeypatch, tmp_path
    ):
        import rasterio

        # Listed first, so the scenes after it move up a place in the records.
        scenes = {1987: {"d87": {(0, 0): (0.9, 0.1)}, **self.SCENES[1987]}}
        _Catalog(monkeypatch, scenes, missing=("d87",))
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        with np.load(tmp_path / "years" / "landsat_scenes_ethiopia_1987.npz") as kept:
            assert list(kept["missing"]) == ["d87"]
            assert "d87" not in kept["scene_ids"].tolist()
            ids = kept["scene_ids"][kept["scene"]]
            assert sorted(set(ids.tolist())) == ["a87", "b87", "c87"]
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert tags["scenes"] == "3"
        assert tags["missing"].startswith("1 scene ") and "d87" in tags["missing"]

    def test_a_year_kept_before_missing_scenes_were_recorded_is_used(self, monkeypatch, tmp_path):
        # Years kept before December 25, 2026 have no "missing": a missing file
        # stopped those runs, so none of them lacks a scene.
        _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        path = tmp_path / "years" / "landsat_scenes_ethiopia_1987.npz"
        with np.load(path) as kept:
            older = {key: kept[key] for key in kept.files if key != "missing"}
        np.savez_compressed(path, **older)
        (tmp_path / _expected_filename("ethiopia")).unlink()
        catalog = _Catalog(monkeypatch, self.SCENES)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        assert [s["datetime"][:4] for s in catalog.searches] == ["1986"]

    def test_scenes_linked_elsewhere_than_https_are_set_aside_kept_and_counted(
        self, monkeypatch, tmp_path
    ):
        scenes = {1987: {**self.SCENES[1987], "d87": {}}}
        catalog = _Catalog(monkeypatch, scenes, elsewhere=("d87",))
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        assert not any("d87" in hrefs["red"] for hrefs, _ in catalog.reads)
        with np.load(tmp_path / "years" / "landsat_scenes_ethiopia_1987.npz") as kept:
            assert list(kept["set_aside"]) == ["d87"]
            assert "d87" not in list(kept["scene_ids"])
        import rasterio

        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert tags["scenes"] == "3"
        assert tags["set_aside"].startswith("1 scene ")

    def test_a_year_whose_scenes_were_all_set_aside_is_not_a_year_with_scenes(
        self, monkeypatch, tmp_path
    ):
        import rasterio

        scenes = {1985: {"z85": {}}, 1987: self.SCENES[1987]}
        _Catalog(monkeypatch, scenes, elsewhere=("z85",))
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=1987)
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            tags = ds.tags()
        assert (tags["years_with_scenes"], tags["scenes"]) == ("1", "3")
        assert "z85" in tags["set_aside"]


def _bands(ndvi):
    """(red, nir) giving the NDVI, red 0.1."""
    return 0.1, 0.1 * (1 + ndvi) / (1 - ndvi)


_ETM, _OLI = "LE07_L2SP_168055_20150310_x_02_", "LC08_L2SP_168055_20150318_x_02_"
_OVERLAP = {(0, 0): 0.30, (0, 1): 0.40, (0, 2): 0.50}
_ONE_SCALE_SCENES = {
    2015: {
        **{
            f"{_ETM}{n}": {**{c: _bands(v) for c, v in _OVERLAP.items()}, (1, 0): _bands(0.4)}
            for n in "ab"
        },
        **{f"{_OLI}{n}": {c: _bands(v + 0.03) for c, v in _OVERLAP.items()} for n in "ab"},
    },
    2016: {"LC08_L2SP_168055_20160318_x_02_c": {(1, 0): _bands(0.43)}},
}
_ONE_SCALE_PLATFORMS = {f"{_ETM}{n}": "landsat-7" for n in "ab"}


class TestOneScale:
    """ETM+ and OLI in March 2015 on three cells, OLI 0.03 above; ETM+ alone saw a
    fourth cell in 2015 (0.40) and OLI alone in 2016 (0.43): on one scale its
    trend is flat, as delivered it greens by 0.03 a year."""

    SCENES, PLATFORMS = _ONE_SCALE_SCENES, _ONE_SCALE_PLATFORMS

    def _run(self, monkeypatch, tmp_path, **options):
        import rasterio

        _Catalog(monkeypatch, self.SCENES, platforms=self.PLATFORMS)
        monkeypatch.setattr("scripts.ingest.download_landsat._FIRST_YEAR", 2015)
        download_landsat("ethiopia", dest_dir=tmp_path, end_year=2016, **options)
        with rasterio.open(tmp_path / _expected_filename("ethiopia")) as ds:
            return float(_written(tmp_path).values[1, 0]), ds.tags()

    def test_by_default_the_region_fits_its_own_line_onto_olis_scale(self, monkeypatch, tmp_path):
        slope, tags = self._run(monkeypatch, tmp_path, min_pairs=3)
        assert slope == pytest.approx(0.0, abs=1e-5)
        assert tags["harmonize"] == "region"
        assert "ETM+ to OLI +0.0300 + 1.0000 x" in tags["sensors"]

    def test_roy_et_als_line_can_be_chosen(self, monkeypatch, tmp_path):
        slope, tags = self._run(monkeypatch, tmp_path, harmonize="roy2016")
        assert slope == pytest.approx(0.43 - (0.0235 + 0.9723 * 0.40), abs=1e-5)
        assert "Roy et al. 2016" in tags["sensors"]

    def test_the_sensors_can_be_left_as_delivered(self, monkeypatch, tmp_path):
        slope, tags = self._run(monkeypatch, tmp_path, harmonize="none")
        assert slope == pytest.approx(0.03, abs=1e-5)
        assert "not harmonized" in tags["sensors"]

    def test_too_few_overlap_months_stop_the_run_after_the_years_are_kept(
        self, monkeypatch, tmp_path
    ):
        with pytest.raises(ValueError, match="roy2016"):
            self._run(monkeypatch, tmp_path)  # 3 cell-months, 1000 asked
        assert (tmp_path / "years" / "landsat_scenes_ethiopia_2016.npz").exists()

    def test_the_script_takes_the_choice(self, monkeypatch):
        import sys

        import scripts.ingest.download_landsat as module

        seen = {}
        monkeypatch.setattr(module, "download_landsat", lambda **k: seen.update(k))
        monkeypatch.setattr(
            sys, "argv", ["download_landsat.py", "--harmonize", "roy2016", "--min-pairs", "50"]
        )
        module.main()
        assert (seen["harmonize"], seen["min_pairs"]) == ("roy2016", 50)


class TestTheToken:
    def test_the_token_and_its_expiry_are_read_over_https_only(self, monkeypatch):
        from datetime import UTC, datetime

        from scripts.ingest import download_landsat as module

        class Response:
            def __init__(self, url):
                self.url = url

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def geturl(self):
                return self.url

            def read(self):
                return b'{"msft:expiry": "2026-12-25T16:00:56Z", "token": "st=abc&sig=xyz"}'

        monkeypatch.setattr(module, "_open", lambda url: Response(url))
        expiry = datetime(2026, 12, 25, 16, 0, 56, tzinfo=UTC).timestamp()
        assert module._fetch_token() == ("st=abc&sig=xyz", expiry)
        monkeypatch.setattr(module, "_open", lambda url: Response("http://elsewhere/token"))
        with pytest.raises(OSError, match="off https"):
            module._fetch_token()

    def test_a_token_near_its_expiry_is_replaced_before_a_read(self, monkeypatch):
        import time

        from scripts.ingest import download_landsat as module

        fetched = []

        def fetch(expires_in):
            def token():
                fetched.append(1)
                return f"t{len(fetched)}", time.time() + expires_in

            return token

        monkeypatch.setattr(module, "_fetch_token", fetch(3600.0))
        sign = module._Signer()
        assert (sign("https://x/a.TIF"), sign("https://x/b.TIF?old")) == (
            "https://x/a.TIF?t1",
            "https://x/b.TIF?t1",
        )
        fetched.clear()
        monkeypatch.setattr(module, "_fetch_token", fetch(60.0))  # inside the margin
        sign = module._Signer()
        assert (sign("https://x/a.TIF"), sign("https://x/b.TIF")) == (
            "https://x/a.TIF?t1",
            "https://x/b.TIF?t2",
        )

    def test_a_redirect_off_https_is_refused(self):
        import urllib.request

        from scripts.ingest.download_landsat import _HttpsOnlyRedirect

        request = urllib.request.Request("https://planetarycomputer.microsoft.com/api/sas/v1/token")
        with pytest.raises(OSError, match="off https"):
            _HttpsOnlyRedirect().redirect_request(
                request, None, 302, "Found", {}, "http://elsewhere/token"
            )


def test_the_script_brings_its_own_geotiff_writer():
    # The tests import rioxarray, which gives xarray its .rio writer; the script
    # did not, so a real run failed at the end, after reading every scene.
    import subprocess
    import sys
    from pathlib import Path

    code = "import sys, scripts.ingest.download_landsat; print('rioxarray' in sys.modules)"
    root = Path(__file__).parents[3]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.stdout.strip() == "True", out.stderr
