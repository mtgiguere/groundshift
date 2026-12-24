"""The QGIS plugin's link to the engine: how it starts Groundshift, what it
asks for, and how it reads a finished run. No QGIS needed: this runs in CI."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from qgis_plugin.groundshift_qgis import engine


class TestCommand:
    def test_the_groundshift_program_runs_as_is(self):
        assert engine.engine_command(r"C:\venv\Scripts\groundshift.exe") == [
            r"C:\venv\Scripts\groundshift.exe"
        ]

    @pytest.mark.parametrize(
        "program",
        [r"C:\Python312\python.exe", "/usr/bin/python3", r"C:\venv\Scripts\pythonw.exe"],
    )
    def test_a_python_runs_groundshift_as_a_module(self, program):
        assert engine.engine_command(program) == [program, "-m", "groundshift"]

    def test_the_check_does_not_depend_on_the_machine_s_path_rules(self, monkeypatch):
        # CI runs on Linux, where a backslash is not a separator and Path() saw
        # "C:\Python312\python.exe" as one name; QGIS runs on any OS.
        from pathlib import PurePosixPath

        monkeypatch.setattr(engine, "Path", PurePosixPath)
        assert engine.engine_command(r"C:\Python312\python.exe")[1:] == ["-m", "groundshift"]
        assert engine.engine_command(r"C:\python312\Scripts\groundshift.exe") == [
            r"C:\python312\Scripts\groundshift.exe"
        ]

    def test_no_program_is_refused_with_what_to_set(self):
        with pytest.raises(ValueError, match="groundshift.exe, or the python.exe"):
            engine.engine_command("  ")


class TestEnvironment:
    QGIS_ENV = {
        "PATH": r"C:\QGIS\bin;C:\Windows",
        "PYTHONHOME": r"C:\QGIS\apps\Python39",
        "PYTHONPATH": r"C:\QGIS\apps\qgis\python",
        "PROJ_LIB": r"C:\QGIS\share\proj",
        "PROJ_DATA": r"C:\QGIS\share\proj",
        "GDAL_DATA": r"C:\QGIS\share\gdal",
        "GDAL_DRIVER_PATH": r"C:\QGIS\bin\gdalplugins",
        "USERPROFILE": r"C:\Users\someone",
    }

    def test_qgis_s_own_python_and_gdal_settings_are_not_passed_on(self):
        # QGIS sets these for its Python 3.9 and its GDAL; Groundshift's Python
        # would not start with PYTHONHOME pointing at QGIS's, and its GDAL would
        # read QGIS's PROJ database.
        env = engine.engine_env(self.QGIS_ENV)
        for name in ("PYTHONHOME", "PYTHONPATH", "PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
            assert name not in env
        assert "GDAL_DRIVER_PATH" not in env

    def test_everything_else_is_kept(self):
        env = engine.engine_env(self.QGIS_ENV)
        assert env["PATH"] == r"C:\QGIS\bin;C:\Windows"
        assert env["USERPROFILE"] == r"C:\Users\someone"

    def test_the_report_comes_back_as_utf_8(self):
        # Place names such as Karacadağ must not arrive as "?".
        env = engine.engine_env({})
        assert env["PYTHONIOENCODING"] == "utf-8"
        assert env["PYTHONUTF8"] == "1"

    def test_the_caller_s_environment_is_not_changed(self):
        original = dict(self.QGIS_ENV)
        engine.engine_env(self.QGIS_ENV)
        assert self.QGIS_ENV == original


CHOICES = {
    "crops": [{"id": "coffee", "name": "Coffee (Arabica)"}, {"id": "tea", "name": "Tea"}],
    "regions": [{"id": "ethiopia", "countries": ["Ethiopia"]}],
    "phases": ["describe", "predict", "prescribe"],
    "water": ["rainfed", "irrigated"],
    "rainfall": ["balance", "annual"],
    "inputs": ["low", "intermediate", "high"],
    "default_baseline": "1981-2000",
    "default_gcms": ["MIROC6", "MRI-ESM2-0"],
}


class TestChoices:
    def test_read_from_groundshift_list(self):
        choices = engine.parse_choices(json.dumps(CHOICES))
        assert choices.crops == [("coffee", "Coffee (Arabica)"), ("tea", "Tea")]
        assert choices.regions == [("ethiopia", "Ethiopia")]
        assert choices.phases == ["describe", "predict", "prescribe"]
        assert choices.water == ["rainfed", "irrigated"]
        assert choices.rainfall == ["balance", "annual"]
        assert choices.inputs == ["low", "intermediate", "high"]
        assert choices.default_baseline == "1981-2000"
        assert choices.default_gcms == ["MIROC6", "MRI-ESM2-0"]

    def test_output_that_is_not_the_list_is_refused_with_its_start(self):
        with pytest.raises(ValueError, match="Traceback"):
            engine.parse_choices("Traceback (most recent call last): ...")

    def test_a_list_missing_a_field_is_refused(self):
        partial = {k: v for k, v in CHOICES.items() if k != "regions"}
        with pytest.raises(ValueError, match="regions"):
            engine.parse_choices(json.dumps(partial))


class TestRunArguments:
    def test_a_describe_run(self):
        args = engine.run_arguments(
            crop="coffee", region="ethiopia", phase="describe", water="rainfed",
            baseline="", gcms=[], out=Path("C:/runs/a"),
        )  # fmt: skip
        assert args == [
            "run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe",
            "--water", "rainfed", "--out", str(Path("C:/runs/a")),
        ]  # fmt: skip

    def test_a_rainfall_method_is_passed_when_chosen(self):
        args = engine.run_arguments(
            crop="wheat", region="ethiopia", phase="describe", water="rainfed",
            rainfall="annual", baseline="", gcms=[], out=Path("o"),
        )  # fmt: skip
        assert args[args.index("--rainfall") + 1] == "annual"
        default = engine.run_arguments(
            crop="wheat", region="ethiopia", phase="describe", water="rainfed",
            baseline="", gcms=[], out=Path("o"),
        )  # fmt: skip
        assert "--rainfall" not in default

    def test_an_irrigated_run_takes_no_rainfall_method(self):
        with pytest.raises(ValueError, match="rain-fed"):
            engine.run_arguments(
                crop="wheat", region="ethiopia", phase="describe", water="irrigated",
                rainfall="annual", baseline="", gcms=[], out=Path("o"),
            )  # fmt: skip

    def test_an_input_level_is_passed_when_chosen(self):
        args = engine.run_arguments(
            crop="wheat", region="ethiopia", phase="describe", water="irrigated",
            inputs="high", baseline="", gcms=[], out=Path("o"),
        )  # fmt: skip
        assert args[args.index("--inputs") + 1] == "high"
        default = engine.run_arguments(
            crop="wheat", region="ethiopia", phase="describe", water="rainfed",
            baseline="", gcms=[], out=Path("o"),
        )  # fmt: skip
        assert "--inputs" not in default

    def test_an_input_level_with_annual_rainfall_limits_is_refused(self):
        # The rainfall limits replace the agro-climatic constraints the level sets.
        with pytest.raises(ValueError, match="annual"):
            engine.run_arguments(
                crop="wheat", region="ethiopia", phase="describe", water="rainfed",
                rainfall="annual", inputs="high", baseline="", gcms=[], out=Path("o"),
            )  # fmt: skip

    def test_a_baseline_is_passed_when_given(self):
        args = engine.run_arguments(
            crop="coffee", region="ethiopia", phase="describe", water="rainfed",
            baseline=" 2001-2020 ", gcms=[], out=Path("o"),
        )  # fmt: skip
        assert args[args.index("--baseline") + 1] == "2001-2020"

    def test_a_baseline_is_not_passed_to_predict(self):
        # Predict scores the projections alone, and refuses --baseline.
        args = engine.run_arguments(
            crop="coffee", region="ethiopia", phase="predict", water="rainfed",
            baseline="2001-2020", gcms=["MIROC6"], out=Path("o"),
        )  # fmt: skip
        assert "--baseline" not in args

    def test_climate_models_are_passed_for_projections(self):
        args = engine.run_arguments(
            crop="coffee", region="ethiopia", phase="prescribe", water="rainfed",
            baseline="", gcms=["MIROC6", "MRI-ESM2-0"], out=Path("o"),
        )  # fmt: skip
        assert args[args.index("--gcm") :][:3] == ["--gcm", "MIROC6", "MRI-ESM2-0"]

    def test_climate_models_are_not_passed_to_describe(self):
        # Describe scores today's climate; no model is involved.
        args = engine.run_arguments(
            crop="coffee", region="ethiopia", phase="describe", water="rainfed",
            baseline="", gcms=["MIROC6"], out=Path("o"),
        )  # fmt: skip
        assert "--gcm" not in args

    def test_a_projection_needs_at_least_one_model(self):
        with pytest.raises(ValueError, match="climate model"):
            engine.run_arguments(
                crop="coffee", region="ethiopia", phase="predict", water="rainfed",
                baseline="", gcms=[], out=Path("o"),
            )  # fmt: skip


class TestRunFolder:
    def test_each_run_gets_a_new_folder_named_for_it(self, tmp_path):
        folder = engine.new_run_folder(
            tmp_path, "coffee", "ethiopia", "prescribe", datetime(2026, 12, 20, 14, 3, 9)
        )
        assert folder == tmp_path / "coffee_ethiopia_prescribe_20261220-140309"
        assert not folder.exists()

    def test_a_folder_already_there_is_not_reused(self, tmp_path):
        when = datetime(2026, 12, 20, 14, 3, 9)
        (tmp_path / "coffee_ethiopia_prescribe_20261220-140309").mkdir()
        folder = engine.new_run_folder(tmp_path, "coffee", "ethiopia", "prescribe", when)
        assert folder == tmp_path / "coffee_ethiopia_prescribe_20261220-140309-2"


def _write_run(folder, layers, about=None, report="Groundshift — Describe phase\n"):
    folder.mkdir(parents=True)
    for layer in layers:
        (folder / layer["file"]).write_bytes(b"")
    record = {
        "groundshift": "0.1.0",
        "about": about
        or {
            "crop": "coffee",
            "region": "ethiopia",
            "phase": "describe",
            "water": "rain-fed (default; --water irrigated for irrigated farms)",
            "data": ["WorldClim 2.1 ..., 1981-2000 average (10m)"],
            "caveats": ["dry_months: evaporation estimated from temperature only"],
            "plugins": [],
        },
        "layers": layers,
        "report": "report.txt",
    }
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    (folder / "report.txt").write_text(report, encoding="utf-8")


SUITABILITY = {"file": "suitability.tif", "what": "coffee suitability", "type": "raster",
               "kind": "suitability"}  # fmt: skip


class TestReadRun:
    def test_layers_come_back_with_their_full_paths(self, tmp_path):
        _write_run(tmp_path / "run", [SUITABILITY])
        run = engine.read_run(tmp_path / "run")
        assert [(lyr.path, lyr.kind, lyr.what) for lyr in run.layers] == [
            (tmp_path / "run" / "suitability.tif", "suitability", "coffee suitability")
        ]
        assert run.layers[0].name == "suitability"
        assert run.report == "Groundshift — Describe phase\n"

    def test_a_layer_whose_file_is_missing_is_refused(self, tmp_path):
        _write_run(tmp_path / "run", [SUITABILITY])
        (tmp_path / "run" / "suitability.tif").unlink()
        with pytest.raises(FileNotFoundError, match="suitability.tif"):
            engine.read_run(tmp_path / "run")

    def test_a_layer_of_a_kind_the_plugin_does_not_know_is_refused(self, tmp_path):
        # A newer Groundshift than the plugin: say so rather than load it unstyled.
        _write_run(tmp_path / "run", [dict(SUITABILITY, kind="drought")])
        with pytest.raises(ValueError, match="drought.*update the plugin"):
            engine.read_run(tmp_path / "run")

    def test_the_group_is_named_for_the_run(self, tmp_path):
        _write_run(tmp_path / "coffee_ethiopia_describe_20261220-140309", [SUITABILITY])
        run = engine.read_run(tmp_path / "coffee_ethiopia_describe_20261220-140309")
        assert run.group_name == "Groundshift: coffee, ethiopia, describe (20261220-140309)"


class TestProvenanceText:
    def test_says_what_every_layer_rests_on(self):
        text = engine.provenance_text(
            {
                "crop": "coffee",
                "region": "ethiopia",
                "phase": "prescribe",
                "water": "rain-fed",
                "data": ["WorldClim baseline", "CMIP6 mean of 5 models"],
                "seasons": ["growing season: ..."],
                "caveats": ["one", "two"],
                "plugins": [],
                "context": ["land tenure: heading", "Ethiopia: 21%"],
            }
        )
        assert text.splitlines() == [
            "Groundshift run: coffee, ethiopia, prescribe",
            "Water: rain-fed",
            "Data:",
            "- WorldClim baseline",
            "- CMIP6 mean of 5 models",
            "Seasons:",
            "- growing season: ...",
            "Caveats:",
            "- one",
            "- two",
            "Plugins: none",
            "Context (not scored):",
            "- land tenure: heading",
            "- Ethiopia: 21%",
        ]


def test_the_plugin_knows_every_kind_of_layer_the_engine_writes():
    # Otherwise a run from this Groundshift would be refused by its own plugin.
    from groundshift.outputs.gis import KINDS
    from qgis_plugin.groundshift_qgis import styles

    assert set(engine.KNOWN_KINDS) == set(KINDS) | {"anchors"}
    assert set(styles.RASTER_KINDS) == set(KINDS)


def _layer(name, kind):
    return engine.Layer(Path(f"{name}.tif"), name, name, kind, "raster")


class TestVisibleByDefault:
    """One main layer per run is switched on; the rest load switched off, so
    stacked layers do not hide each other."""

    def test_describe_shows_suitability_and_the_anchors(self):
        layers = [_layer("suitability", "suitability"), _layer("divergence", "divergence"),
                  _layer("ndvi_trend", "trend"), _layer("anchors", "anchors")]  # fmt: skip
        assert engine.visible_by_default(layers) == {"suitability", "anchors"}

    def test_predict_shows_the_first_projection(self):
        layers = [_layer("suitability_ssp245_2021-2040", "suitability"),
                  _layer("suitability_ssp585_2081-2100", "suitability")]  # fmt: skip
        assert engine.visible_by_default(layers) == {"suitability_ssp245_2021-2040"}

    def test_prescribe_shows_the_first_change(self):
        layers = [_layer("suitability_baseline", "suitability"),
                  _layer("change_ssp245_2021-2040", "change"),
                  _layer("opportunity_ssp245_2021-2040", "opportunity"),
                  _layer("loss_ssp245_2021-2040", "loss"),
                  _layer("change_ssp585_2081-2100", "change")]  # fmt: skip
        assert engine.visible_by_default(layers) == {"change_ssp245_2021-2040"}


class TestLoadedMessage:
    def _run(self, layers):
        return engine.Run(Path("x"), {}, layers, "")

    def test_says_what_is_shown_and_where_the_rest_are(self):
        run = self._run([_layer("suitability_baseline", "suitability"),
                         _layer("change_ssp245_2021-2040", "change"),
                         _layer("loss_ssp245_2021-2040", "loss"),
                         _layer("anchors", "anchors")])  # fmt: skip
        assert engine.loaded_message(run, "G") == (
            "Loaded 4 layers into 'G'. Showing change_ssp245_2021-2040 and the anchors; "
            "tick the others in the Layers panel to see them."
        )

    def test_one_layer_needs_no_directions(self):
        run = self._run([_layer("suitability", "suitability")])
        assert engine.loaded_message(run, "G") == "Loaded 1 layer into 'G'."

    def test_no_anchors_none_mentioned(self):
        run = self._run([_layer("suitability", "suitability"), _layer("trend", "trend")])
        assert engine.loaded_message(run, "G") == (
            "Loaded 2 layers into 'G'. Showing suitability; "
            "tick the others in the Layers panel to see them."
        )
