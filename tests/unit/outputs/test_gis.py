"""GIS files from a run: GeoTIFF grids and a GeoPackage of anchors, each
carrying the same provenance the console prints, plus run.json and report.txt.

QGIS and ArcGIS Pro open both formats natively, so a run's results can be
used in the tools people already have (docs/USAGE.md, "Using the results in
QGIS or ArcGIS Pro").
"""

import json

import numpy as np
import pytest
import rasterio
import xarray as xr

from groundshift.outputs.gis import GisOutput

ABOUT = {
    "crop": "coffee",
    "region": "ethiopia",
    "phase": "describe",
    "water": "rain-fed",
    "data": ["WorldClim 2.1, 1981-2000 average (10m)"],
    "caveats": ["dry_months: evaporation estimated from temperature only"],
    "plugins": [],
}


def _grid(values, north_first=True, crs="EPSG:4326"):
    """A 10′ grid with cell centres, as WorldClim's."""
    values = np.asarray(values, dtype="float64")
    ny, nx = values.shape
    y = 15.0 - 1 / 12 - np.arange(ny) / 6
    x = 33.0 + 1 / 12 + np.arange(nx) / 6
    if not north_first:
        y, values = y[::-1], values[::-1]
    da = xr.DataArray(values, coords={"y": y, "x": x}, dims=("y", "x"))
    return da.rio.write_crs(crs) if crs else da


def _finish(tmp_path, build, about=ABOUT, report="Groundshift — Describe phase\n"):
    out = GisOutput(tmp_path / "run")
    out.about(**about)
    build(out)
    out.finish(report)
    return tmp_path / "run"


class TestRasters:
    def test_a_grid_is_written_where_it_lies(self, tmp_path):
        folder = _finish(
            tmp_path,
            lambda o: o.raster(
                "suitability", _grid([[0.1, 0.2], [0.3, np.nan]]), "x", kind="suitability"
            ),
        )
        with rasterio.open(folder / "suitability.tif") as src:
            assert src.crs.to_epsg() == 4326
            assert src.transform.a == pytest.approx(1 / 6)
            assert src.transform.e == pytest.approx(-1 / 6)  # north up
            assert (src.transform.c, src.transform.f) == pytest.approx((33.0, 15.0))
            band = src.read(1)
            assert src.dtypes[0] == "float32"
        np.testing.assert_allclose(band[0], [0.1, 0.2], rtol=1e-6)
        assert band[1, 0] == pytest.approx(0.3) and np.isnan(band[1, 1])

    def test_a_south_first_grid_is_written_north_up(self, tmp_path):
        da = _grid([[0.1, 0.2], [0.3, 0.4]], north_first=False)
        folder = _finish(tmp_path, lambda o: o.raster("s", da, "x", kind="suitability"))
        with rasterio.open(folder / "s.tif") as src:
            assert src.transform.e < 0
            np.testing.assert_allclose(src.read(1), [[0.1, 0.2], [0.3, 0.4]], rtol=1e-6)

    def test_every_layer_says_what_it_is_and_carries_the_run_s_provenance(self, tmp_path):
        da = _grid([[0.5, 0.5], [0.5, 0.5]])
        folder = _finish(
            tmp_path, lambda o: o.raster("s", da, "coffee suitability, 0 to 1", kind="suitability")
        )
        with rasterio.open(folder / "s.tif") as src:
            tags = src.tags()
            assert src.descriptions == ("coffee suitability, 0 to 1",)
        assert tags["layer"] == "coffee suitability, 0 to 1"
        assert tags["crop"] == "coffee" and tags["phase"] == "describe"
        assert tags["data_1"] == "WorldClim 2.1, 1981-2000 average (10m)"
        assert tags["caveat_1"] == "dry_months: evaporation estimated from temperature only"
        assert tags["plugins"] == "none"
        assert tags["report"] == "report.txt"

    def test_a_grid_without_a_crs_takes_the_one_the_caller_names(self, tmp_path):
        out = GisOutput(tmp_path / "run", crs_if_unset="EPSG:4326")
        out.about(**ABOUT)
        out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]], crs=None), "x", kind="suitability")
        out.finish("")
        with rasterio.open(tmp_path / "run" / "s.tif") as src:
            assert src.crs.to_epsg() == 4326

    def test_a_grid_without_a_crs_is_refused_when_none_is_named(self, tmp_path):
        out = GisOutput(tmp_path / "run")
        out.about(**ABOUT)
        with pytest.raises(ValueError, match="coordinate reference system"):
            out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]], crs=None), "x", kind="suitability")

    def test_a_grid_that_is_not_on_a_map_is_refused(self, tmp_path):
        out = GisOutput(tmp_path / "run")
        with pytest.raises(ValueError, match="map coordinates"):
            out.raster("s", xr.DataArray(np.ones((2, 2))), "x", kind="suitability")

    def test_a_grid_with_more_than_one_value_per_cell_is_refused(self, tmp_path):
        # Twelve monthly values per cell are twelve layers, not one.
        monthly = _grid([[0.5, 0.5], [0.5, 0.5]]).expand_dims(month=12)
        out = GisOutput(tmp_path / "run")
        with pytest.raises(ValueError, match="one value per cell"):
            out.raster("s", monthly, "x", kind="suitability")

    @pytest.mark.parametrize("values", [[[0.5, 0.5]], [[0.5], [0.5]]])
    def test_a_grid_too_small_to_know_its_cell_size_is_refused(self, tmp_path, values):
        # GDAL would write it with no georeference at all, and say nothing.
        out = GisOutput(tmp_path / "run")
        with pytest.raises(ValueError, match="cell size"):
            out.raster("s", _grid(values), "x", kind="suitability")

    def test_a_mask_is_written_as_ones_and_zeros(self, tmp_path):
        mask = _grid([[1.0, 0.0], [0.0, 1.0]]) > 0.5
        folder = _finish(
            tmp_path, lambda o: o.raster("zone", mask, "opportunity zone", kind="opportunity")
        )
        with rasterio.open(folder / "zone.tif") as src:
            assert src.dtypes[0] == "uint8"
            assert src.read(1).tolist() == [[1, 0], [0, 1]]


class TestAnchors:
    def test_anchor_boxes_are_written_with_their_results(self, tmp_path):
        import geopandas as gpd

        row = {
            "name": "Yirgacheffe / Sidama",
            "role": "origin_center",
            "score": 0.553,
            "expected_min": 0.70,
            "alert": True,
            "basis": "cells at 991-2263 m only (43 cells)",
        }
        folder = _finish(tmp_path, lambda o: o.anchors([((37.90, 5.84, 39.14, 7.17), row)]))
        frame = gpd.read_file(folder / "anchors.gpkg", layer="anchors")
        assert frame.crs.to_epsg() == 4326
        assert frame.loc[0, "name"] == "Yirgacheffe / Sidama"
        assert frame.loc[0, "score"] == pytest.approx(0.553)
        assert bool(frame.loc[0, "alert"]) is True
        assert frame.geometry[0].bounds == pytest.approx((37.90, 5.84, 39.14, 7.17))


class TestRunRecord:
    def test_run_json_lists_every_file_and_the_run_s_provenance(self, tmp_path):
        def build(o):
            o.raster(
                "suitability",
                _grid([[0.5, 0.5], [0.5, 0.5]]),
                "coffee suitability, 0 to 1",
                kind="suitability",
            )
            o.anchors([((37.9, 5.8, 39.1, 7.2), {"name": "Sidama"})])

        folder = _finish(tmp_path, build)
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        assert record["layers"] == [
            {
                "file": "suitability.tif",
                "what": "coffee suitability, 0 to 1",
                "type": "raster",
                "kind": "suitability",
            },
            {
                "file": "anchors.gpkg",
                "what": "calibration anchors",
                "type": "vector",
                "kind": "anchors",
            },
        ]
        assert record["about"] == ABOUT
        assert record["report"] == "report.txt"
        assert "groundshift" in record

    def test_report_txt_is_the_report_as_printed(self, tmp_path):
        folder = _finish(tmp_path, lambda o: None, report="Groundshift — Describe phase\n  x\n")
        assert (folder / "report.txt").read_text(encoding="utf-8") == (
            "Groundshift — Describe phase\n  x\n"
        )


class TestTheFolder:
    def test_a_folder_holding_files_is_refused_before_anything_runs(self, tmp_path):
        # Files from an earlier run would sit beside this run's and be taken for them.
        (tmp_path / "run").mkdir()
        (tmp_path / "run" / "suitability.tif").write_bytes(b"old")
        with pytest.raises(FileExistsError, match="not empty"):
            GisOutput(tmp_path / "run")

    def test_an_empty_folder_is_used(self, tmp_path):
        (tmp_path / "run").mkdir()
        _finish(
            tmp_path,
            lambda o: o.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]]), "x", kind="suitability"),
        )
        assert (tmp_path / "run" / "s.tif").exists()

    def test_nothing_is_written_until_the_run_finishes(self, tmp_path):
        out = GisOutput(tmp_path / "run")
        out.about(**ABOUT)
        out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]]), "x", kind="suitability")
        assert not (tmp_path / "run").exists()

    def test_a_layer_of_an_unknown_kind_is_refused(self, tmp_path):
        # Tools style layers by kind; a misspelt kind would load unstyled, unnoticed.
        out = GisOutput(tmp_path / "run")
        with pytest.raises(ValueError, match="kind"):
            out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]]), "x", kind="suitabilty")

    def test_two_layers_cannot_share_a_name(self, tmp_path):
        out = GisOutput(tmp_path / "run")
        out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]]), "x", kind="suitability")
        with pytest.raises(ValueError, match="already"):
            out.raster("s", _grid([[0.5, 0.5], [0.5, 0.5]]), "y", kind="suitability")
