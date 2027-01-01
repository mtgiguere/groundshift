"""CHIRPS v3 monthly rain over a region: windowed reads of the global files."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from groundshift.core.imagery.chirps import SOURCE_TAG
from scripts.ingest import download_chirps as dc

# A box at the grid's own corner, so a small file stands in for the global one.
BOX = [-180.0, 58.5, -178.0, 60.0]
SEA = (3, 5)  # a pixel CHIRPS has no value for, inside the box


def _write_month(folder, year, month, origin=(-180.0, 60.0), shape=(40, 60)):
    rows, cols = shape
    values = (year * 100 + month + np.arange(rows * cols).reshape(rows, cols) / 1000).astype(
        "float32"
    )
    values[SEA] = -9999.0
    path = folder / f"chirps-v3.0.{year}.{month:02d}.cog"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=cols,
        height=rows,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(origin[0], origin[1], 0.05, 0.05),
    ) as ds:
        ds.write(values, 1)
    return values


@pytest.fixture(autouse=True)
def pauses(monkeypatch):
    """The pauses asked for, in seconds, without waiting them out."""
    asked = []
    monkeypatch.setattr(dc.time, "sleep", asked.append)
    return asked


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    for year in (2000, 2001):
        for month in range(1, 13):
            _write_month(folder, year, month)
    return folder


def _run(source, dest, **kwargs):
    template = str(source / "chirps-v3.0.{year}.{month:02d}.cog")
    return dc.download_chirps("testland", BOX, 2000, 2001, dest, url_template=template, **kwargs)


class TestWindow:
    def test_ethiopia(self):
        assert dc.window_for([33.0, 3.0, 48.0, 15.0]) == Window(4260, 900, 300, 240)

    def test_a_box_off_the_grid_is_refused(self):
        with pytest.raises(ValueError, match="0.05"):
            dc.window_for([33.02, 3.0, 48.0, 15.0])

    def test_a_box_beyond_sixty_degrees_is_refused(self):
        with pytest.raises(ValueError, match="60"):
            dc.window_for([10.0, 50.0, 20.0, 65.0])


class TestDownload:
    def test_each_month_of_the_box(self, source, tmp_path):
        path = _run(source, tmp_path / "chirps")
        assert path == tmp_path / "chirps" / "chirps_monthly_testland.tif"
        with rasterio.open(path) as ds:
            assert ds.count == 24
            assert ds.descriptions[0] == "2000-01" and ds.descriptions[-1] == "2001-12"
            assert ds.res == pytest.approx((0.05, 0.05))
            assert (ds.transform.c, ds.transform.f) == pytest.approx((-180.0, 60.0))
            assert (ds.height, ds.width) == (30, 40)
            june = ds.read(6)
            tags = ds.tags()
        expected = (200006 + np.arange(40 * 60).reshape(40, 60) / 1000)[:30, :40]
        expected[SEA] = np.nan
        np.testing.assert_allclose(june, expected.astype("float32"))
        assert tags["source"] == SOURCE_TAG
        assert "10.15780/G2JQ0P" in tags["citation"]
        assert "public domain" in tags["licence"]
        assert tags["units"] == "mm per month"

    def test_a_file_on_another_grid_is_refused(self, tmp_path):
        folder = tmp_path / "shifted"
        folder.mkdir()
        for year in (2000, 2001):
            for month in range(1, 13):
                _write_month(folder, year, month, origin=(-179.0, 60.0))
        with pytest.raises(ValueError, match="grid"):
            _run(folder, tmp_path / "chirps")

    def test_a_file_shifted_north_or_south_is_refused(self, tmp_path):
        folder = tmp_path / "shifted"
        folder.mkdir()
        for year in (2000, 2001):
            for month in range(1, 13):
                _write_month(folder, year, month, origin=(-180.0, 61.0))
        with pytest.raises(ValueError, match="grid"):
            _run(folder, tmp_path / "chirps")

    def test_a_stopped_run_picks_up_where_it_stopped(self, source, tmp_path):
        dest = tmp_path / "chirps"
        cache = dest / "months" / "testland"
        cache.mkdir(parents=True)
        kept = np.full((30, 40), 7.0, dtype="float32")
        np.save(cache / "2000-03.npy", kept)
        (source / "chirps-v3.0.2000.03.cog").unlink()  # read again, it would fail
        path = _run(source, dest)
        with rasterio.open(path) as ds:
            np.testing.assert_array_equal(ds.read(3), kept)

    def test_each_month_read_is_kept_until_the_file_is_written(self, source, tmp_path):
        dest = tmp_path / "chirps"
        (source / "chirps-v3.0.2001.12.cog").unlink()
        with pytest.raises(Exception):
            _run(source, dest)
        assert (dest / "months" / "testland" / "2001-11.npy").exists()
        assert not (dest / "chirps_monthly_testland.tif").exists()

    def test_the_kept_months_go_once_the_file_is_written(self, source, tmp_path):
        dest = tmp_path / "chirps"
        _run(source, dest)
        assert not (dest / "months" / "testland").exists()

    def test_a_file_already_there_is_not_read_again(self, source, tmp_path):
        dest = tmp_path / "chirps"
        first = _run(source, dest)
        for path in source.iterdir():
            path.unlink()
        assert _run(source, dest) == first

    def test_a_pause_between_one_read_and_the_next(self, source, tmp_path, pauses):
        _run(source, tmp_path / "chirps", pause=3.0)
        assert pauses == [3.0] * 23

    def test_no_pause_for_a_month_already_kept(self, source, tmp_path, pauses):
        cache = tmp_path / "chirps" / "months" / "testland"
        cache.mkdir(parents=True)
        for month in range(1, 13):
            np.save(cache / f"2000-{month:02d}.npy", np.zeros((30, 40), dtype="float32"))
        _run(source, tmp_path / "chirps", pause=3.0)
        assert pauses == [3.0] * 11

    def test_a_month_cut_off_while_saving_is_read_again(self, source, tmp_path, monkeypatch):
        dest = tmp_path / "chirps"
        save = np.save

        def cut_off(path, values):
            with open(path, "wb") as f:
                f.write(b"half a file")
            raise OSError("the power went")

        monkeypatch.setattr(dc.np, "save", cut_off)
        with pytest.raises(OSError, match="the power went"):
            _run(source, dest)
        monkeypatch.setattr(dc.np, "save", save)
        with rasterio.open(_run(source, dest)) as ds:
            assert ds.read(1)[0, 0] == pytest.approx(200001)


class TestMain:
    def test_the_region_and_years_are_passed(self, monkeypatch):
        seen = {}

        def fake(region, bbox, start, end, *args, pause=None, **kwargs):
            seen.update(region=region, bbox=bbox, start=start, end=end, pause=pause)

        monkeypatch.setattr(dc, "download_chirps", fake)
        dc.main(["--region", "ethiopia", "--start", "1990", "--end", "2000", "--pause", "9"])
        assert seen == {
            "region": "ethiopia",
            "bbox": [33.0, 3.0, 48.0, 15.0],
            "start": 1990,
            "end": 2000,
            "pause": 9.0,
        }

    def test_a_read_the_server_refuses_says_how_to_go_on(self, monkeypatch):
        def refused(*args, **kwargs):
            raise rasterio.errors.RasterioIOError("HTTP response code: 429")

        monkeypatch.setattr(dc, "download_chirps", refused)
        with pytest.raises(SystemExit, match="429.*months read so far are kept.*again"):
            dc.main(["--region", "ethiopia"])

    def test_the_cause_of_a_failed_read_is_named(self, monkeypatch):
        def failed(*args, **kwargs):
            cause = RuntimeError("HTTP response code: 503")
            raise rasterio.errors.RasterioIOError("Read failed.") from cause

        monkeypatch.setattr(dc, "download_chirps", failed)
        with pytest.raises(SystemExit, match="Read failed.*503"):
            dc.main(["--region", "ethiopia"])

    def test_landsats_years_by_default(self, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            dc, "download_chirps", lambda r, b, start, end, *a, **k: seen.update(s=start, e=end)
        )
        dc.main(["--region", "ethiopia"])
        assert seen == {"s": 1985, "e": 2023}
