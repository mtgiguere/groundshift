"""--out: a run's results as GIS files, beside the report it prints.

Each layer carries the provenance the console prints (data, caveats,
plugins), so a layer opened in QGIS or ArcGIS Pro still says what it rests on.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr

from groundshift.cli import build_arg_parser, main
from groundshift.models.anchor_score import AnchorScore
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.calibration_anchor import CalibrationAnchor
from groundshift.models.describe_result import DescribeResult
from groundshift.models.divergence_result import DivergenceResult
from groundshift.models.predict_result import PredictProjection, PredictResult
from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.trend_result import TrendResult


def _grid(values):
    # One-degree cells over southern Ethiopia, with no CRS attached, as ERA5's grids.
    return xr.DataArray(
        np.asarray(values, dtype="float64"),
        dims=("y", "x"),
        coords={"y": [7.5, 6.5], "x": [38.5, 39.5]},
    )


def _suitability(values):
    grid = _grid(values)
    return SuitabilityResult(score=grid, confidence=xr.ones_like(grid))


_DESCRIBE = ("--region", "ethiopia", "--phase", "describe")


def _main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["groundshift", "run", "--crop", "coffee", *argv])
    main()


def _printed(out, prefix):
    return next(line[len(prefix) :] for line in out.splitlines() if line.startswith(prefix))


def _printed_list(out, heading):
    lines = out.splitlines()
    start = lines.index(heading) + 1
    items = []
    for line in lines[start:]:
        if not line.startswith("    - "):
            break
        items.append(line[len("    - ") :])
    return items


def _tags(path):
    with rasterio.open(path) as src:
        return src.tags()


def _band(path):
    with rasterio.open(path) as src:
        return src.read(1)


class TestTheOption:
    def test_no_files_unless_asked(self):
        args = build_arg_parser().parse_args(
            ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
        )
        assert args.out is None

    def test_names_a_folder(self):
        args = build_arg_parser().parse_args(
            ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
            + ["--out", "results/coffee"]
        )
        assert args.out == Path("results/coffee")


class TestDescribe:
    @staticmethod
    def _run(monkeypatch, folder, anchors=(), scores=(), crop="coffee"):
        result = DescribeResult(suitability=_suitability([[0.2, 0.8], [np.nan, 0.5]]))
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=result),
            patch("groundshift.cli.load_anchors_from_profile", return_value=list(anchors)),
            patch("groundshift.cli.score_anchors", return_value=list(scores)),
            patch("groundshift.cli._crop_area", return_value=(None, "every cell in the box")),
            patch("groundshift.cli._anchor_elevation", return_value=None),
        ):
            argv = ["groundshift", "run", "--crop", crop, *_DESCRIBE, "--out", str(folder)]
            monkeypatch.setattr(sys, "argv", argv)
            main()

    def test_the_score_is_written_as_a_map(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        band = _band(tmp_path / "run" / "suitability.tif")
        assert band[0].tolist() == pytest.approx([0.2, 0.8])
        assert np.isnan(band[1, 0])
        with rasterio.open(tmp_path / "run" / "suitability.tif") as src:
            assert src.crs.to_epsg() == 4326
            assert (src.transform.c, src.transform.f) == pytest.approx((38.0, 8.0))

    def test_the_layer_carries_the_provenance_the_console_prints(
        self, monkeypatch, tmp_path, capsys
    ):
        self._run(monkeypatch, tmp_path / "run")
        out = capsys.readouterr().out
        tags = _tags(tmp_path / "run" / "suitability.tif")
        assert tags["data_1"] == _printed(out, "  baseline: ")
        assert tags["water"] == _printed(out, "  water:   ")
        caveats = _printed_list(out, "  caveats:")
        assert caveats
        assert [tags[f"caveat_{i}"] for i in range(1, len(caveats) + 1)] == caveats
        assert tags["plugins"] == "none"
        assert (tags["crop"], tags["region"], tags["phase"]) == ("coffee", "ethiopia", "describe")

    def test_a_crop_with_no_season_carries_no_season_lines(self, monkeypatch, tmp_path):
        # The console prints none for tea; "seasons: none" would read as "no season".
        self._run(monkeypatch, tmp_path / "run", crop="tea")
        tags = _tags(tmp_path / "run" / "suitability.tif")
        assert not [key for key in tags if key.startswith("season")]

    def test_season_definitions_are_carried_as_printed(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, tmp_path / "run", crop="wheat")
        out = capsys.readouterr().out
        tags = _tags(tmp_path / "run" / "suitability.tif")
        labels = [
            "winter season",
            "sub-tropical wheat",
            "spring wheat",
            "tropical highland wheat, 100-145 days",
            "tropical highland wheat, 160-190 days",
            "seasons",
            "water balance",
            "agro-climatic constraints",
        ]
        for k, label in enumerate(labels, start=1):
            assert tags[f"season_{k}"] == f"{label}: " + _printed(out, f"  {label}: ")

    def test_the_report_is_kept_as_printed(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, tmp_path / "run")
        out = capsys.readouterr().out
        report = (tmp_path / "run" / "report.txt").read_text(encoding="utf-8")
        assert report.startswith("Groundshift — Describe phase\n")
        assert out == report + f"  files:   {tmp_path / 'run'} (run.json lists each layer)\n"

    def test_run_json_lists_the_layers(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
        assert [layer["file"] for layer in record["layers"]] == ["suitability.tif"]
        assert record["about"]["phase"] == "describe"

    def test_anchors_are_written_with_their_scores(self, monkeypatch, tmp_path):
        import geopandas as gpd

        anchor = CalibrationAnchor(
            "sidama", "Sidama", "origin_center", BoundingBox(38.0, 6.0, 39.0, 7.0)
        )
        judged = AnchorScore(anchor, 0.553, 1.0, 0.7, True, basis="43 cells")
        self._run(monkeypatch, tmp_path / "run", anchors=[anchor], scores=[judged])
        frame = gpd.read_file(tmp_path / "run" / "anchors.gpkg", layer="anchors")
        row = frame.iloc[0]
        assert (row["name"], row["role"], row["basis"]) == ("Sidama", "origin_center", "43 cells")
        assert row["score"] == pytest.approx(0.553)
        assert row["expected_min"] == pytest.approx(0.7)
        assert bool(row["alert"]) is True
        assert frame.geometry.iloc[0].bounds == pytest.approx((38.0, 6.0, 39.0, 7.0))

    def test_an_anchor_outside_the_region_says_so(self, monkeypatch, tmp_path):
        # The console prints "n/a (outside region)"; a blank score alone would not say why.
        import geopandas as gpd

        anchor = CalibrationAnchor(
            "huila", "Colombia Huila", "production_reference", BoundingBox(-76.5, 1.5, -75.0, 3.0)
        )
        outside = AnchorScore(anchor, float("nan"), float("nan"), 0.6, False)
        self._run(monkeypatch, tmp_path / "run", anchors=[anchor], scores=[outside])
        row = gpd.read_file(tmp_path / "run" / "anchors.gpkg", layer="anchors").iloc[0]
        assert pd.isna(row["score"])
        assert row["not_judged"] == "outside region"

    def test_imagery_layers_are_written_naming_their_satellite(self, monkeypatch, tmp_path):
        result = DescribeResult(
            suitability=_suitability([[0.2, 0.8], [0.4, 0.5]]),
            divergence=DivergenceResult(surface=_grid([[0.1, -0.2], [0.0, 0.3]])),
            trend=TrendResult(slope=_grid([[0.002, -0.001], [0.0, 0.004]])),
        )
        folder = tmp_path / "run"
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=result),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            _main(
                monkeypatch,
                *_DESCRIBE,
                *("--imagery", "sentinel2", "landsat", "--out", str(folder)),
            )
        np.testing.assert_allclose(
            _band(folder / "divergence.tif"), [[0.1, -0.2], [0.0, 0.3]], rtol=1e-6
        )
        np.testing.assert_allclose(
            _band(folder / "ndvi_trend.tif"), [[0.002, -0.001], [0.0, 0.004]], rtol=1e-5
        )
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        assert [layer["kind"] for layer in record["layers"]] == [
            "suitability",
            "divergence",
            "trend",
        ]
        assert "Sentinel-2" in _tags(folder / "divergence.tif")["layer"]
        assert "Landsat" in _tags(folder / "ndvi_trend.tif")["layer"]

    def test_a_folder_holding_files_is_refused_before_the_run(self, monkeypatch, tmp_path):
        (tmp_path / "run").mkdir()
        (tmp_path / "run" / "suitability.tif").write_bytes(b"from another run")
        with patch("groundshift.cli.DescribePhaseRunner.run") as run:
            with pytest.raises(SystemExit, match="not empty"):
                _main(monkeypatch, *_DESCRIBE, "--out", str(tmp_path / "run"))
        run.assert_not_called()

    def test_a_run_that_fails_writes_nothing(self, monkeypatch, tmp_path):
        with patch(
            "groundshift.cli.DescribePhaseRunner.run", side_effect=FileNotFoundError("tmin.tif")
        ):
            with pytest.raises(SystemExit):
                _main(monkeypatch, *_DESCRIBE, "--out", str(tmp_path / "run"))
        assert not (tmp_path / "run").exists()


class TestPredict:
    def test_each_projection_is_a_layer_named_by_scenario_and_period(
        self, monkeypatch, tmp_path, capsys
    ):
        result = PredictResult(
            projections=[
                PredictProjection("ssp245", 2040, _suitability([[0.1, 0.2], [0.3, 0.4]])),
                PredictProjection("ssp585", 2100, _suitability([[0.5, 0.6], [0.7, 0.8]])),
            ]
        )
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=result):
            _main(monkeypatch, "--region", "ethiopia", "--phase", "predict", "--out", str(tmp_path))
        out = capsys.readouterr().out
        first = tmp_path / "suitability_ssp245_2021-2040.tif"
        np.testing.assert_allclose(_band(first), [[0.1, 0.2], [0.3, 0.4]], rtol=1e-6)
        assert _band(tmp_path / "suitability_ssp585_2081-2100.tif")[0, 0] == pytest.approx(0.5)
        assert _tags(first)["data_1"] == _printed(out, "  climate: ")
        assert _tags(first)["layer"] == "coffee suitability, ssp245 2021-2040, 0 (unsuitable) to 1"


class TestPrescribe:
    @staticmethod
    def _run(monkeypatch, folder):
        describe = DescribeResult(suitability=_suitability([[0.2, 0.8], [np.nan, 0.5]]))
        predict = PredictResult(
            projections=[PredictProjection("ssp245", 2040, _suitability([[0.4, 0.6], [1, 1]]))]
        )
        change = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, _grid([[0.2, -0.2], [np.nan, 0.05]]))
            ]
        )
        with (
            patch("groundshift.cli._CONTEXT_DIR", folder.parent / "no_context_data"),
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=describe),
            patch("groundshift.cli.PredictPhaseRunner.run", return_value=predict),
            patch("groundshift.cli.PrescribePhaseRunner.run", return_value=change),
        ):
            _main(monkeypatch, "--region", "ethiopia", "--phase", "prescribe", "--out", str(folder))

    def test_today_change_and_zones_are_layers(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
        assert [layer["file"] for layer in record["layers"]] == [
            "suitability_baseline.tif",
            "change_ssp245_2021-2040.tif",
            "opportunity_ssp245_2021-2040.tif",
            "loss_ssp245_2021-2040.tif",
        ]

    def test_each_layer_says_its_kind(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
        assert [layer["kind"] for layer in record["layers"]] == [
            "suitability",
            "change",
            "opportunity",
            "loss",
        ]

    def test_change_is_written_as_computed(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        band = _band(tmp_path / "run" / "change_ssp245_2021-2040.tif")
        assert band[0].tolist() == pytest.approx([0.2, -0.2])

    def test_zones_are_one_or_zero_and_blank_where_there_is_no_data(self, monkeypatch, tmp_path):
        # A cell with no score is not "not a zone": it is unknown.
        self._run(monkeypatch, tmp_path / "run")
        gain = _band(tmp_path / "run" / "opportunity_ssp245_2021-2040.tif")
        loss = _band(tmp_path / "run" / "loss_ssp245_2021-2040.tif")
        assert gain[0].tolist() == [1, 0] and gain[1, 1] == 0 and np.isnan(gain[1, 0])
        assert loss[0].tolist() == [0, 1] and loss[1, 1] == 0 and np.isnan(loss[1, 0])

    def test_a_zone_layer_says_its_rule(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        what = _tags(tmp_path / "run" / "opportunity_ssp245_2021-2040.tif")["layer"]
        assert what == (
            "opportunity zone, ssp245 2021-2040: 1 = suitability now below 0.3 and rising "
            "by more than 0.1; 0 = not; blank = no data"
        )

    def test_layers_name_today_s_data_and_the_projections(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, tmp_path / "run")
        out = capsys.readouterr().out
        tags = _tags(tmp_path / "run" / "change_ssp245_2021-2040.tif")
        assert tags["data_1"] == _printed(out, "  baseline: ")
        assert tags["data_2"] == _printed(out, "  climate: ")

    def test_the_context_goes_with_the_files(self, monkeypatch, tmp_path):
        self._run(monkeypatch, tmp_path / "run")
        record = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
        assert record["about"]["context"] == [
            "land tenure: no data (run python scripts/ingest/download_land_tenure.py)"
        ]
