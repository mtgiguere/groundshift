"""One scene read onto a region's 0.1 degree cells, clouds left out
(groundshift/core/imagery/scene_reader.py)."""

import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from groundshift.core.imagery.scene_reader import (
    Product,
    cell_centres,
    median_by_cell,
    read_scene,
    read_scenes,
    region_grid,
)

REGION = [38.0, 8.0, 38.3, 8.1]  # three cells, west to east
CLEAR, CLOUD = 1, 2


def _clear(quality):
    return quality == CLEAR


def _product(**changes):
    settings = {
        "bands": {"red": "B04"},
        "quality": "QA",
        "band_overview": 1,
        "quality_overview": 1,
        "scale": 1e-4,
        "offset": 0.0,
        "clear": _clear,
        "grow": 0,
    }
    return Product(**{**settings, **changes})


def _write(path, values, west=38.0, overviews=(2,)):
    # 0.001 degree pixels: a 0.1 degree cell is 100 x 100 of them.
    profile = {
        "driver": "GTiff",
        "height": values.shape[0],
        "width": values.shape[1],
        "count": 1,
        "dtype": values.dtype,
        "crs": "EPSG:4326",
        "transform": from_origin(west, 8.1, 0.001, 0.001),
        "nodata": 0,
        "tiled": True,
        "blockxsize": 64,
        "blockysize": 64,
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(values, 1)
        ds.build_overviews(list(overviews), Resampling.nearest)
    return str(path)


def _scene(tmp_path, red, quality, west=38.0):
    return {
        "B04": _write(tmp_path / "red.tif", red, west),
        "QA": _write(tmp_path / "qa.tif", quality, west),
    }


def _read(hrefs, product):
    transform, shape = region_grid(REGION)
    return read_scene(hrefs, product, transform, shape)


class TestTheRegionsCells:
    def test_the_grid_starts_at_the_regions_north_west_corner(self):
        transform, shape = region_grid([33.0, 3.0, 48.0, 15.0])
        assert shape == (120, 150)
        assert (transform.c, transform.f, transform.a, transform.e) == (33.0, 15.0, 0.1, -0.1)

    def test_cells_are_labelled_by_their_centres_north_first(self):
        y, x = cell_centres([33.0, 3.0, 48.0, 15.0])
        assert (y[0], y[-1], x[0], x[-1]) == (14.95, 3.05, 33.05, 47.95)


class TestReadingAScene:
    def test_each_cell_is_the_mean_of_its_clear_pixels_as_reflectance(self, tmp_path):
        red = np.full((100, 200), 1000, dtype="uint16")
        red[:, 100:] = 2000
        quality = np.full((100, 200), CLEAR, dtype="uint8")
        red[:40, :50], quality[:40, :50] = 9000, CLOUD  # a bright cloud the layer flags
        red[60:, 150:] = 0  # nodata
        bands = _read(_scene(tmp_path, red, quality), _product())
        assert bands["red"].shape == (1, 3)
        # The cloud's 9000 would raise the west cell to 0.132; nodata would lower the east.
        np.testing.assert_allclose(bands["red"][0, :2], [0.1, 0.2], rtol=1e-6)

    def test_the_scale_and_offset_turn_numbers_into_reflectance(self, tmp_path):
        red = np.full((100, 100), 10000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        bands = _read(_scene(tmp_path, red, quality), _product(scale=2.75e-05, offset=-0.2))
        assert bands["red"][0, 0] == pytest.approx(0.075)

    def test_numbers_outside_the_valid_range_are_left_out(self, tmp_path):
        # USGS's valid range for Landsat surface reflectance, 7273-43636, is
        # reflectance 0 to 1: below it, dark water reads below zero.
        red = np.full((100, 100), 10000, dtype="uint16")
        red[:50] = 5000
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        product = _product(scale=2.75e-05, offset=-0.2, valid=(7273, 43636))
        bands = _read(_scene(tmp_path, red, quality), product)
        assert bands["red"][0, 0] == pytest.approx(0.075)

    def test_a_cell_the_scene_does_not_cover_or_that_is_all_cloud_has_no_value(self, tmp_path):
        red = np.full((100, 200), 1000, dtype="uint16")
        quality = np.full((100, 200), CLEAR, dtype="uint8")
        quality[:, :100] = CLOUD
        bands = _read(_scene(tmp_path, red, quality), _product())
        assert np.isnan(bands["red"][0, 0])  # all cloud
        assert bands["red"][0, 1] == pytest.approx(0.1)
        assert np.isnan(bands["red"][0, 2])  # beyond the scene

    def test_a_scene_away_from_the_region_gives_no_values(self, tmp_path):
        red = np.full((100, 100), 1000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        bands = _read(_scene(tmp_path, red, quality, west=40.0), _product())
        assert np.isnan(bands["red"]).all()

    def test_growing_the_mask_leaves_out_the_pixels_beside_a_cloud(self, tmp_path):
        # The bands' overviews mix neighbouring pixels while the quality layer's sample
        # one, so a cloud's edge leaks into the pixels beside it.
        red = np.full((100, 100), 1000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        quality[40:60, 40:60] = CLOUD
        red[39:61, 39:61] = 5000  # the cloud and the ring of pixels it bleeds into
        red[40:60, 40:60] = 9000
        plain = _read(_scene(tmp_path, red, quality), _product())
        grown = _read(_scene(tmp_path, red, quality), _product(grow=1))
        assert plain["red"][0, 0] > 0.1
        assert grown["red"][0, 0] == pytest.approx(0.1)

    def test_the_named_overview_is_read(self, tmp_path):
        # Columns alternate 1000 and 3000: the x2 overview, sampled, keeps the 1000s.
        red = np.full((100, 100), 1000, dtype="uint16")
        red[:, 1::2] = 3000
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        hrefs = _scene(tmp_path, red, quality)
        full = _read(hrefs, _product())
        overview = _read(hrefs, _product(band_overview=2, quality_overview=2))
        assert full["red"][0, 0] == pytest.approx(0.2)
        assert overview["red"][0, 0] == pytest.approx(0.1)

    def test_a_missing_overview_is_refused_by_name(self, tmp_path):
        red = np.full((100, 100), 1000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        with pytest.raises(ValueError, match="x16"):
            _read(_scene(tmp_path, red, quality), _product(band_overview=16, quality_overview=16))

    def test_a_quality_layer_on_other_pixels_than_the_bands_is_refused(self, tmp_path):
        red = np.full((100, 100), 1000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        with pytest.raises(ValueError, match="quality"):
            _read(_scene(tmp_path, red, quality), _product(quality_overview=2))


class TestTheMedianByCell:
    def test_each_cell_is_the_median_of_the_scenes_that_saw_it(self):
        cells = np.array([0, 0, 0, 2, 2])
        values = np.array([0.1, 0.5, 0.2, 0.4, 0.6])
        grid = median_by_cell(cells, values, (1, 3))
        np.testing.assert_allclose(grid, [[0.2, np.nan, 0.5]])


class TestReadingManyScenes:
    SCENES = [("a", {"B04": "a_red", "QA": "a_qa"}), ("b", {"B04": "b_red", "QA": "b_qa"})]

    def _reader(self, monkeypatch, read):
        from groundshift.core.imagery import scene_reader

        monkeypatch.setattr(scene_reader, "read_scene", read)

    def test_each_scene_keeps_the_cells_where_every_band_has_a_value(self, monkeypatch):
        def read(hrefs, product, transform, shape):
            if hrefs["B04"] == "a_red":
                red, nir = [[0.1, np.nan, 0.3]], [[0.4, 0.4, np.nan]]
                return {"red": np.array(red), "nir": np.array(nir)}
            return {"red": np.full((1, 3), 0.5), "nir": np.full((1, 3), 0.6)}

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        product = _product(bands={"red": "B04", "nir": "B08"})
        cells, values, scene, missing = read_scenes(
            self.SCENES, product, transform, shape, workers=2
        )
        assert missing == []
        order = np.lexsort((values["red"], cells))
        np.testing.assert_array_equal(cells[order], [0, 0, 1, 2])
        np.testing.assert_allclose(values["red"][order], [0.1, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(values["nir"][order], [0.4, 0.6, 0.6, 0.6])
        np.testing.assert_array_equal(scene[order], [0, 1, 1, 1])  # which scene each came from

    def test_links_are_signed_as_they_are_read(self, monkeypatch):
        seen = []

        def read(hrefs, product, transform, shape):
            seen.append(hrefs)
            return {"red": np.full(shape, 0.1)}

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        read_scenes(self.SCENES[:1], _product(), transform, shape, sign=lambda h: h + "?t")
        assert seen == [{"B04": "a_red?t", "QA": "a_qa?t"}]

    def test_a_scene_that_fails_to_read_is_tried_again(self, monkeypatch):
        tries = []

        def read(hrefs, product, transform, shape):
            tries.append(1)
            if len(tries) < 3:
                raise OSError("connection reset")
            return {"red": np.full(shape, 0.1)}

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        cells, _, _, _ = read_scenes(self.SCENES[:1], _product(), transform, shape)
        assert len(tries) == 3 and cells.size == 3

    def test_a_scene_that_keeps_failing_stops_the_run_by_name(self, monkeypatch):
        def read(hrefs, product, transform, shape):
            raise OSError("connection reset")

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        with pytest.raises(RuntimeError, match="Scene a "):
            read_scenes(self.SCENES[:1], _product(), transform, shape)

    def test_a_scene_the_store_does_not_hold_is_set_aside_not_tried_again(self, monkeypatch):
        # Planetary Computer lists LC09_L2SP_171058_20221121_02_T1 but answers 404
        # for its files (December 2026): trying again cannot help, and one missing
        # file should not stop a run of 80,000 scenes.
        import rasterio.errors

        tries = []

        def read(hrefs, product, transform, shape):
            tries.append(hrefs["B04"])
            if hrefs["B04"] == "b_red":
                raise rasterio.errors.RasterioIOError("HTTP response code: 404")
            return {"red": np.full(shape, 0.1)}

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        cells, _, scene, missing = read_scenes(self.SCENES, _product(), transform, shape)
        assert missing == ["b"]
        assert tries.count("b_red") == 1
        assert set(scene.tolist()) == {0} and cells.size == 3

    def test_a_file_that_is_not_a_geotiff_is_tried_again_then_set_aside(self, monkeypatch):
        # Planetary Computer holds an HTML page of 14,407 bytes under the name of
        # LC08_L2SP_168052_20221108's QA_PIXEL.TIF (December 2026). A damaged
        # transfer could look the same, so it is tried again first.
        import rasterio.errors

        tries = []

        def read(hrefs, product, transform, shape):
            tries.append(hrefs["B04"])
            if hrefs["B04"] == "b_red":
                raise rasterio.errors.RasterioIOError(
                    "'/vsicurl/https://store/b/QA.TIF' not recognized as being in a "
                    "supported file format."
                )
            return {"red": np.full(shape, 0.1)}

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        _, _, _, missing = read_scenes(self.SCENES, _product(), transform, shape)
        assert missing == ["b"]
        assert tries.count("b_red") == 3

    def test_other_http_errors_are_tried_again(self, monkeypatch):
        tries = []

        def read(hrefs, product, transform, shape):
            tries.append(1)
            raise OSError("HTTP response code: 503")

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        with pytest.raises(RuntimeError, match="Scene a "):
            read_scenes(self.SCENES[:1], _product(), transform, shape)
        assert len(tries) == 3

    def test_a_wrong_setting_is_not_tried_again(self, monkeypatch):
        tries = []

        def read(hrefs, product, transform, shape):
            tries.append(1)
            raise ValueError("no x16 overview")

        self._reader(monkeypatch, read)
        transform, shape = region_grid(REGION)
        with pytest.raises(ValueError, match="x16"):
            read_scenes(self.SCENES[:1], _product(), transform, shape)
        assert len(tries) == 1

    def test_scenes_are_warped_one_at_a_time(self, monkeypatch, tmp_path):
        # rasterio 1.5.0's reproject from arrays warned "Dataset has no geotransform"
        # once in about 700 threaded calls (177 scenes over Lake Tana, four passes),
        # never one at a time: the reads run in threads, the warps do not.
        import threading
        import time

        from groundshift.core.imagery import scene_reader

        red = np.full((100, 100), 1000, dtype="uint16")
        quality = np.full((100, 100), CLEAR, dtype="uint8")
        scenes = []
        for n in range(6):
            folder = tmp_path / str(n)
            folder.mkdir()
            scenes.append((str(n), _scene(folder, red, quality)))
        running, most, lock = [0], [0], threading.Lock()
        real = scene_reader.reproject

        def counting(*args, **kwargs):
            with lock:
                running[0] += 1
                most[0] = max(most[0], running[0])
            time.sleep(0.02)
            try:
                return real(*args, **kwargs)
            finally:
                with lock:
                    running[0] -= 1

        monkeypatch.setattr(scene_reader, "reproject", counting)
        transform, shape = region_grid(REGION)
        cells, _, _, _ = read_scenes(scenes, _product(), transform, shape, workers=6)
        assert most[0] == 1
        assert cells.size == 6


class TestLinks:
    def test_scenes_with_a_link_other_than_https_are_set_aside(self):
        from groundshift.core.imagery.scene_reader import https_only

        # Earth Search links a few re-catalogued Sentinel-2 scenes to the
        # requester-pays JP2 bucket, which anonymous reads cannot open.
        scenes = [
            ("a", {"red": "https://cogs/a/B04.tif", "scl": "https://cogs/a/SCL.tif"}),
            ("b", {"red": "s3://sentinel-s2-l2a/b/B04.jp2", "scl": "https://cogs/b/SCL.tif"}),
            ("c", {"red": "http://cogs/c/B04.tif", "scl": "https://cogs/c/SCL.tif"}),
        ]
        readable, set_aside = https_only(scenes)
        assert [scene_id for scene_id, _ in readable] == ["a"]
        assert set_aside == ["b", "c"]

    def test_a_server_that_never_answers_times_out_rather_than_hangs(self, monkeypatch):
        # A read hung for an hour and a half on a stalled connection: GDAL waits
        # for ever unless told otherwise. A timeout raises an OSError, which
        # read_scenes tries again.
        import socket
        import threading

        from groundshift.core.imagery import scene_reader

        assert 0 < int(scene_reader._GDAL_ENV["GDAL_HTTP_TIMEOUT"]) <= 120
        assert 0 < int(scene_reader._GDAL_ENV["GDAL_HTTP_CONNECTTIMEOUT"]) <= 60
        monkeypatch.setitem(scene_reader._GDAL_ENV, "GDAL_HTTP_TIMEOUT", "1")
        monkeypatch.setitem(scene_reader._GDAL_ENV, "GDAL_HTTP_MAX_RETRY", "0")
        silent = socket.create_server(("127.0.0.1", 0))
        held = []
        threading.Thread(target=lambda: held.append(silent.accept()), daemon=True).start()
        port = silent.getsockname()[1]
        raised = []

        def read():
            try:
                url = f"http://127.0.0.1:{port}/scene"
                transform, shape = region_grid(REGION)
                read_scene(
                    {"QA": f"{url}/QA.tif", "B04": f"{url}/B04.tif"}, _product(), transform, shape
                )
            except Exception as exc:  # noqa: BLE001 (the test reports what it was)
                raised.append(exc)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reader.join(timeout=30)
        silent.close()
        assert not reader.is_alive(), "the read was still waiting after 30 s"
        assert len(raised) == 1 and isinstance(raised[0], OSError), raised
