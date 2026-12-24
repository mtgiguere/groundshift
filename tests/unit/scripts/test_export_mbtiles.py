import sqlite3

import numpy as np
import pytest
import xarray as xr

from scripts.export_mbtiles import (
    GAIN_COLOR,
    _encode_png_rgba,
    _mask_to_rgba,
    _tile_bounds,
    _tiles_for_bounds,
    export_mbtiles,
)


def _mask_with_coords(shape=(4, 8), lat_range=(10, -10), lon_range=(-20, 20)):
    lats = np.linspace(lat_range[0], lat_range[1], shape[0])
    lons = np.linspace(lon_range[0], lon_range[1], shape[1])
    data = np.zeros(shape, dtype=float)
    data[1, 3] = 1.0  # one True cell near centre
    return xr.DataArray(data, coords={"lat": lats, "lon": lons}, dims=["lat", "lon"])


class TestTileBounds:
    def test_zoom0_covers_world_lon(self):
        west, _, east, _ = _tile_bounds(0, 0, 0)
        assert west == pytest.approx(-180, abs=1)
        assert east == pytest.approx(180, abs=1)

    def test_zoom0_covers_world_lat(self):
        _, south, _, north = _tile_bounds(0, 0, 0)
        assert south == pytest.approx(-85.05, abs=0.1)
        assert north == pytest.approx(85.05, abs=0.1)

    def test_zoom1_upper_left_lon(self):
        west, _, east, _ = _tile_bounds(1, 0, 0)
        assert west == pytest.approx(-180, abs=1)
        assert east == pytest.approx(0, abs=1)

    def test_zoom1_upper_left_is_northern_half(self):
        _, south, _, north = _tile_bounds(1, 0, 0)
        assert north > 0
        assert south >= 0

    def test_tile_width_halves_each_zoom(self):
        _, _, e0, _ = _tile_bounds(0, 0, 0)
        w0, _, _, _ = _tile_bounds(0, 0, 0)
        _, _, e1, _ = _tile_bounds(1, 0, 0)
        w1, _, _, _ = _tile_bounds(1, 0, 0)
        assert (e0 - w0) == pytest.approx(2 * (e1 - w1), rel=0.01)


class TestTilesForBounds:
    def test_small_area_returns_at_least_one_tile(self):
        tiles = list(_tiles_for_bounds(-1, -1, 1, 1, zoom=5))
        assert len(tiles) >= 1

    def test_returns_int_tuples(self):
        tiles = list(_tiles_for_bounds(-1, -1, 1, 1, zoom=5))
        for x, y in tiles:
            assert isinstance(x, int) and isinstance(y, int)

    def test_wider_area_gives_more_tiles(self):
        small = list(_tiles_for_bounds(-1, -1, 1, 1, zoom=8))
        large = list(_tiles_for_bounds(-20, -20, 20, 20, zoom=8))
        assert len(large) > len(small)

    def test_tile_x_y_are_non_negative(self):
        for x, y in _tiles_for_bounds(-10, -10, 10, 10, zoom=4):
            assert x >= 0 and y >= 0


class TestMaskToRgba:
    def test_returns_correct_shape(self):
        mask = _mask_with_coords()
        tile_bounds = _tile_bounds(3, 3, 3)
        rgba = _mask_to_rgba(mask, *tile_bounds, color=(0, 200, 100, 180))
        assert rgba.shape == (256, 256, 4)

    def test_out_of_bounds_tile_returns_transparent(self):
        mask = _mask_with_coords()
        # tile completely outside mask extent
        rgba = _mask_to_rgba(mask, 50, 50, 60, 60, color=(0, 200, 100, 180))
        assert rgba.sum() == 0

    def test_tile_west_of_mask_returns_transparent(self):
        # Mask lons are 0..20 (min=0). True cell is in leftmost lon column (lon=0).
        # Tile is west of mask: east=-5 < lon_vals.min()=0.
        # With the lat/lon mixup bug: east(-5) < lat_vals.min()(-10) is False →
        # bounds check doesn't fire → pixels at lons [-20,-5] map to nearest lon=0
        # → True cell renders → rgba.sum() > 0. Correct code returns transparent.
        lats = np.linspace(10, -10, 4)
        lons = np.linspace(0, 20, 4)
        data = np.zeros((4, 4), dtype=float)
        data[1, 0] = 1.0  # True cell at leftmost lon
        mask = xr.DataArray(data, coords={"lat": lats, "lon": lons}, dims=["lat", "lon"])
        rgba = _mask_to_rgba(mask, -20, -5, -5, 5, color=(0, 200, 100, 180))
        assert rgba.sum() == 0

    def test_all_false_mask_returns_transparent(self):
        lats = np.linspace(10, -10, 4)
        lons = np.linspace(-20, 20, 8)
        mask = xr.DataArray(
            np.zeros((4, 8), dtype=float),
            coords={"lat": lats, "lon": lons},
            dims=["lat", "lon"],
        )
        rgba = _mask_to_rgba(mask, -20, -10, 20, 10, color=(0, 200, 100, 180))
        assert rgba.sum() == 0

    def test_true_cell_in_bounds_produces_colored_pixels(self):
        mask = _mask_with_coords()
        # bounds that definitely include our True cell at lat≈3.3, lon≈-2.9
        rgba = _mask_to_rgba(mask, -20, -10, 20, 10, color=(0, 200, 100, 180))
        assert rgba.sum() > 0

    def test_color_values_match_input(self):
        mask = _mask_with_coords()
        color = (255, 0, 128, 200)
        rgba = _mask_to_rgba(mask, -20, -10, 20, 10, color=color)
        colored = rgba[rgba[:, :, 3] > 0]
        assert colored.shape[0] > 0
        assert tuple(colored[0]) == color


class TestEncodePngRgba:
    def test_returns_bytes(self):
        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        result = _encode_png_rgba(rgba)
        assert isinstance(result, bytes)

    def test_has_png_signature(self):
        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        result = _encode_png_rgba(rgba)
        assert result[:8] == b"\x89PNG\r\n\x1a\n"

    def test_nonempty(self):
        rgba = np.zeros((256, 256, 4), dtype=np.uint8)
        assert len(_encode_png_rgba(rgba)) > 0

    def test_colored_png_larger_than_blank(self):
        blank = np.zeros((256, 256, 4), dtype=np.uint8)
        colored = blank.copy()
        colored[100:150, 100:150] = (0, 200, 100, 180)
        assert len(_encode_png_rgba(colored)) >= len(_encode_png_rgba(blank))


class TestExportMbtiles:
    def test_creates_output_file(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=1)
        assert out.exists()

    def test_returns_output_path(self, tmp_path):
        expected = tmp_path / "layer.mbtiles"
        result = export_mbtiles(_mask_with_coords(), expected, min_zoom=0, max_zoom=1)
        assert result == expected

    def test_output_is_valid_sqlite(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=1)
        conn = sqlite3.connect(out)
        conn.execute("SELECT count(*) FROM tiles")
        conn.close()

    def test_metadata_table_exists(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=1)
        conn = sqlite3.connect(out)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        assert "metadata" in tables

    def test_metadata_name_stored(self, tmp_path):
        out = export_mbtiles(
            _mask_with_coords(), tmp_path / "out.mbtiles", name="test_layer", min_zoom=0, max_zoom=1
        )
        conn = sqlite3.connect(out)
        row = conn.execute("SELECT value FROM metadata WHERE name='name'").fetchone()
        conn.close()
        assert row[0] == "test_layer"

    def test_metadata_format_is_png(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=1)
        conn = sqlite3.connect(out)
        row = conn.execute("SELECT value FROM metadata WHERE name='format'").fetchone()
        conn.close()
        assert row[0] == "png"

    def test_metadata_minzoom_stored(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=2, max_zoom=4)
        conn = sqlite3.connect(out)
        row = conn.execute("SELECT value FROM metadata WHERE name='minzoom'").fetchone()
        conn.close()
        assert row[0] == "2"

    def test_metadata_maxzoom_stored(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=2, max_zoom=4)
        conn = sqlite3.connect(out)
        row = conn.execute("SELECT value FROM metadata WHERE name='maxzoom'").fetchone()
        conn.close()
        assert row[0] == "4"

    def test_at_least_one_tile_written_for_mask_with_true_cells(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=3)
        conn = sqlite3.connect(out)
        count = conn.execute("SELECT count(*) FROM tiles").fetchone()[0]
        conn.close()
        assert count > 0

    def test_tile_data_is_valid_png(self, tmp_path):
        out = export_mbtiles(_mask_with_coords(), tmp_path / "out.mbtiles", min_zoom=0, max_zoom=3)
        conn = sqlite3.connect(out)
        row = conn.execute("SELECT tile_data FROM tiles LIMIT 1").fetchone()
        conn.close()
        assert row[0][:8] == b"\x89PNG\r\n\x1a\n"

    def test_creates_parent_dirs(self, tmp_path):
        deep_path = tmp_path / "a" / "b" / "out.mbtiles"
        export_mbtiles(_mask_with_coords(), deep_path, min_zoom=0, max_zoom=1)
        assert deep_path.exists()


class TestTheEnginesGrids:
    """The engine's grids are (y, x) in degrees; the writer read only lat/lon, and
    drew nothing for a y/x mask."""

    _BOUNDS = (-10.0, -5.0, 5.0, 10.0)  # around the zone cell at 3.3 N, 2.9 W

    def test_a_y_x_mask_renders_the_same_tile(self):
        mask = _mask_with_coords()
        expected = _mask_to_rgba(mask, *self._BOUNDS, GAIN_COLOR)
        assert expected.any()
        yx = mask.rename(lat="y", lon="x")
        np.testing.assert_array_equal(_mask_to_rgba(yx, *self._BOUNDS, GAIN_COLOR), expected)

    def test_a_mask_with_longitude_first_renders_the_same_tile(self):
        mask = _mask_with_coords()
        lon_first = mask.transpose("lon", "lat")
        np.testing.assert_array_equal(
            _mask_to_rgba(lon_first, *self._BOUNDS, GAIN_COLOR),
            _mask_to_rgba(mask, *self._BOUNDS, GAIN_COLOR),
        )

    def test_export_writes_the_same_tiles_for_a_y_x_mask(self, tmp_path):
        mask = _mask_with_coords()
        a = export_mbtiles(mask, tmp_path / "a.mbtiles", max_zoom=5)
        b = export_mbtiles(mask.rename(lat="y", lon="x"), tmp_path / "b.mbtiles", max_zoom=5)
        query = "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles ORDER BY 1, 2, 3"
        tiles = [sqlite3.connect(p).execute(query).fetchall() for p in (a, b)]
        assert tiles[0] and tiles[0] == tiles[1]

    def test_a_mask_with_nothing_to_place_it_is_refused(self):
        bare = xr.DataArray(np.ones((2, 2)), dims=["row", "col"])
        with pytest.raises(ValueError, match="y/x"):
            _mask_to_rgba(bare, *self._BOUNDS, GAIN_COLOR)


class TestOnlyTheCellsArePainted:
    def test_nothing_is_painted_beyond_the_grids_edge(self):
        # Each pixel took its nearest cell, so the grid's edge cells were smeared
        # out to the tile's edge. These four 1-degree cells reach 34.5-36.5 E and
        # 8.5-10.5 N; the tile, at 0.1 degree a pixel, reaches 30-40 E, 5-15 N.
        mask = xr.DataArray(
            np.ones((2, 2)), dims=["y", "x"], coords={"y": [10.0, 9.0], "x": [35.0, 36.0]}
        )
        painted = _mask_to_rgba(mask, 30.0, 5.0, 40.0, 15.0, GAIN_COLOR, size=100)[..., 3] > 0
        columns = np.flatnonzero(painted.any(axis=0))
        np.testing.assert_array_equal(columns, np.arange(45, 65))  # 34.55 ... 36.45 E
        rows = np.flatnonzero(painted.any(axis=1))
        assert 19 <= rows.size <= 21 and rows[0] > 40 and rows[-1] < 70

    def test_pixel_rows_follow_web_mercator(self):
        # Zoom 1's north-west tile runs from 85.05 N to the equator. Its rows are
        # even in web mercator, not in latitude: 60 N lies about 58% of the way
        # down, not 29%.
        lats = np.arange(84.75, 0.0, -0.5)
        lons = np.arange(-179.5, 0.0, 1.0)
        zone = np.broadcast_to((lats >= 60.0)[:, None], (lats.size, lons.size)).astype(float)
        mask = xr.DataArray(zone, dims=["lat", "lon"], coords={"lat": lats, "lon": lons})
        rgba = _mask_to_rgba(mask, *_tile_bounds(1, 0, 0), GAIN_COLOR)
        centres = np.degrees(np.arctan(np.sinh(np.pi * (1 - (np.arange(256) + 0.5) / 256))))
        expected = np.flatnonzero((centres >= 60.0) & (centres <= 85.0))  # the cells' edges
        np.testing.assert_array_equal(np.flatnonzero(rgba[:, 128, 3] > 0), expected)


def test_the_bounds_recorded_are_the_cells_outer_edges(tmp_path):
    path = export_mbtiles(_mask_with_coords(), tmp_path / "z.mbtiles", max_zoom=4)
    row = sqlite3.connect(path).execute("SELECT value FROM metadata WHERE name='bounds'")
    west, south, east, north = (float(v) for v in row.fetchone()[0].split(","))
    # Cells 40/7 degrees wide and 20/3 tall, centred from 20 W to 20 E, 10 S to 10 N.
    assert (west, east) == pytest.approx((-20 - 20 / 7, 20 + 20 / 7))
    assert (south, north) == pytest.approx((-10 - 10 / 3, 10 + 10 / 3))
