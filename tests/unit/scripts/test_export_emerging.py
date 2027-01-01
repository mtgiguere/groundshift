import json
from pathlib import Path

import numpy as np
import xarray as xr

from groundshift.models.opportunity_zone import OpportunityZone, OpportunityZoneResult
from scripts.export_emerging import _build_result_data, _output_path


def _fake_opportunity() -> OpportunityZoneResult:
    mask_a = xr.DataArray(np.array([[True, False], [True, True]]))  # 3 cells
    mask_b = xr.DataArray(np.array([[False, False], [True, False]]))  # 1 cell
    return OpportunityZoneResult(
        zones=[
            OpportunityZone("ssp245", 2040, mask_a, "low"),
            OpportunityZone("ssp585", 2100, mask_b, "low"),
        ]
    )


GCMS = ["MRI-ESM2-0", "MIROC6"]


class TestBuildResultData:
    def test_crop_id_matches_input(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["crop_id"] == "coffee"

    def test_region_matches_input(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["region"] == "ethiopia"

    def test_zones_is_list(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert isinstance(data["zones"], list)

    def test_zone_count_matches_opportunity_zones(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert len(data["zones"]) == 2

    def test_zone_has_required_fields(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        zone = data["zones"][0]
        for key in ("scenario", "horizon_year", "cell_count", "confidence"):
            assert key in zone

    def test_cell_count_is_python_int(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert isinstance(data["zones"][0]["cell_count"], int)

    def test_cell_count_correct_for_first_zone(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][0]["cell_count"] == 3

    def test_cell_count_correct_for_second_zone(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][1]["cell_count"] == 1

    def test_scenario_preserved(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][0]["scenario"] == "ssp245"
        assert data["zones"][1]["scenario"] == "ssp585"

    def test_horizon_year_preserved(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][0]["horizon_year"] == 2040
        assert data["zones"][1]["horizon_year"] == 2100

    def test_result_names_the_climate_data_and_models_that_drove_it(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="Some baseline"
        )
        assert data["climate"] == {
            "dataset": "WorldClim 2.1 CMIP6 downscaled projections",
            "models": ["MRI-ESM2-0", "MIROC6"],
        }

    def test_each_zone_names_its_20_year_period(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][0]["period"] == "2021-2040"
        assert data["zones"][1]["period"] == "2081-2100"

    def test_confidence_preserved(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["zones"][0]["confidence"] == "low"


class TestOutputPath:
    def test_uses_crop_and_region_in_filename(self):
        path = _output_path(Path("/some/dir"), "coffee", "ethiopia")
        assert path.name == "coffee_ethiopia.json"

    def test_is_under_results_dir(self):
        path = _output_path(Path("/some/dir"), "coffee", "ethiopia")
        assert path.parent == Path("/some/dir")

    def test_json_extension(self):
        path = _output_path(Path("/some/dir"), "tea", "colombia")
        assert path.suffix == ".json"


class TestExportWritesFile:
    def test_file_is_written(self, tmp_path):
        from unittest.mock import patch

        from groundshift.models.describe_result import DescribeResult
        from groundshift.models.predict_result import PredictProjection, PredictResult
        from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
        from groundshift.models.suitability_result import SuitabilityResult
        from scripts.export_emerging import export_emerging

        score = xr.DataArray(np.array([[0.1, 0.8]]))
        suitability = SuitabilityResult(score=score, confidence=score)
        describe = DescribeResult(suitability=suitability)
        predict = PredictResult(projections=[PredictProjection("ssp245", 2040, suitability)])
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[0.2, -0.1]])))
            ]
        )

        with patch("scripts.export_emerging.DescribePhaseRunner.run", return_value=describe):
            with patch("scripts.export_emerging.PredictPhaseRunner.run", return_value=predict):
                with patch(
                    "scripts.export_emerging.PrescribePhaseRunner.run", return_value=prescribe
                ):
                    export_emerging("coffee", "ethiopia", results_dir=tmp_path)

        assert (tmp_path / "coffee_ethiopia.json").exists()

    def test_written_file_is_valid_json(self, tmp_path):
        from unittest.mock import patch

        from groundshift.models.describe_result import DescribeResult
        from groundshift.models.predict_result import PredictProjection, PredictResult
        from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
        from groundshift.models.suitability_result import SuitabilityResult
        from scripts.export_emerging import export_emerging

        score = xr.DataArray(np.array([[0.1, 0.8]]))
        suitability = SuitabilityResult(score=score, confidence=score)
        describe = DescribeResult(suitability=suitability)
        predict = PredictResult(projections=[PredictProjection("ssp245", 2040, suitability)])
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[0.2, -0.1]])))
            ]
        )

        with patch("scripts.export_emerging.DescribePhaseRunner.run", return_value=describe):
            with patch("scripts.export_emerging.PredictPhaseRunner.run", return_value=predict):
                with patch(
                    "scripts.export_emerging.PrescribePhaseRunner.run", return_value=prescribe
                ):
                    export_emerging("coffee", "ethiopia", results_dir=tmp_path)

        data = json.loads((tmp_path / "coffee_ethiopia.json").read_text())
        assert data["crop_id"] == "coffee"
        assert data["region"] == "ethiopia"
        assert isinstance(data["zones"], list)


def test_result_names_the_baseline_it_measured_change_from():
    data = _build_result_data(
        "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="WorldClim ... 1981-2000"
    )
    assert data["baseline"] == "WorldClim ... 1981-2000"


def test_export_uses_the_clis_default_baseline_and_calculators(tmp_path):
    # The same baseline as `groundshift run` (1981-2000, with the run's
    # calculator settings), so the API serves what the CLI prints.
    from unittest.mock import patch

    from groundshift.cli import DEFAULT_BASELINE
    from groundshift.models.describe_result import DescribeResult
    from groundshift.models.predict_result import PredictProjection, PredictResult
    from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
    from groundshift.models.suitability_result import SuitabilityResult
    from scripts.export_emerging import export_emerging

    score = xr.DataArray(np.array([[0.1, 0.8]]))
    suitability = SuitabilityResult(score=score, confidence=score)
    prescribe = PrescribeResult(
        change_projections=[ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[0.2, -0.1]])))]
    )
    with (
        patch("scripts.export_emerging.DescribePhaseRunner") as describe_cls,
        patch(
            "scripts.export_emerging.PredictPhaseRunner.run",
            return_value=PredictResult(
                projections=[PredictProjection("ssp245", 2040, suitability)]
            ),
        ),
        patch("scripts.export_emerging.PrescribePhaseRunner.run", return_value=prescribe),
    ):
        describe_cls.return_value.run.return_value = DescribeResult(suitability=suitability)
        export_emerging("wine_grape", "ethiopia", results_dir=tmp_path)

    source = describe_cls.call_args.args[0]
    assert f"{DEFAULT_BASELINE} average" in source.provenance()
    assert "dry_months:" in source.provenance()
    time_range = describe_cls.return_value.run.call_args.args[2]
    assert f"{time_range.start.year}-{time_range.end.year}" == DEFAULT_BASELINE
    data = json.loads((tmp_path / "wine_grape_ethiopia.json").read_text())
    # Only the definitions of what wine grape scores (no altitude, no dry months).
    assert data["baseline"].startswith(f"{source.provenance().split(';')[0]};")
    assert "; growing_season_temp_c:" in data["baseline"]
    assert "altitude" not in data["baseline"]
    assert "dry_months" not in data["baseline"]


def test_result_carries_the_profiles_caveats():
    data = _build_result_data(
        "cacao", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B", caveats=["x: y"]
    )
    assert data["caveats"] == ["x: y"]


def test_result_says_it_is_rainfed_suitability():
    # Zones are scored rain-fed, the default; an irrigated farm asks a different question.
    data = _build_result_data("wheat", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B")
    assert data["water"] == "rain-fed"


def _export_with(tmp_path, **options):
    """Run export_emerging with the phases stood in; returns the describe runner's
    constructor call and the JSON written."""
    from unittest.mock import patch

    from groundshift.models.describe_result import DescribeResult
    from groundshift.models.predict_result import PredictProjection, PredictResult
    from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
    from groundshift.models.suitability_result import SuitabilityResult
    from scripts.export_emerging import export_emerging

    score = xr.DataArray(np.array([[0.1, 0.8]]))
    suitability = SuitabilityResult(score=score, confidence=score)
    prescribe = PrescribeResult(
        change_projections=[ChangeProjection("ssp245", 2040, xr.DataArray(np.array([[0.2, -0.1]])))]
    )
    with (
        patch("scripts.export_emerging.DescribePhaseRunner") as describe_cls,
        patch(
            "scripts.export_emerging.PredictPhaseRunner.run",
            return_value=PredictResult(
                projections=[PredictProjection("ssp245", 2040, suitability)]
            ),
        ),
        patch("scripts.export_emerging.PrescribePhaseRunner.run", return_value=prescribe),
    ):
        describe_cls.return_value.run.return_value = DescribeResult(suitability=suitability)
        export_emerging("coffee", "ethiopia", results_dir=tmp_path, **options)
    return describe_cls.call_args, json.loads((tmp_path / "coffee_ethiopia.json").read_text())


def test_export_reads_the_imagery_asked_for_as_the_cli_does(tmp_path):
    # Zone confidence counts the imagery's agreement: without it every zone the
    # API served was "low", whatever the run printed with --imagery.
    from groundshift.cli import imagery_sources

    call, data = _export_with(tmp_path, imagery=["sentinel2", "landsat"])
    sentinel2, landsat = imagery_sources("ethiopia", ["sentinel2", "landsat"])
    assert call.kwargs["imagery_source"].path("ndvi") == sentinel2.path("ndvi")
    assert call.kwargs["landsat_source"].path("ndvi_trend") == landsat.path("ndvi_trend")
    assert data["imagery"] == ["sentinel2_ndvi_ethiopia.tif", "landsat_ndvi_trend_ethiopia.tif"]


def test_export_reads_no_imagery_unless_asked_as_the_cli_does(tmp_path):
    call, data = _export_with(tmp_path)
    assert call.kwargs.get("imagery_source") is None
    assert call.kwargs.get("landsat_source") is None
    assert data["imagery"] == []


def test_the_script_takes_the_clis_imagery_choice(monkeypatch, tmp_path):
    import sys

    import scripts.export_emerging as module

    seen = {}
    monkeypatch.setattr(module, "export_emerging", lambda *a, **k: seen.update(k) or tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_emerging", "--crop", "coffee", "--region", "ethiopia", "--imagery", "landsat"],
    )
    module.main()
    assert seen["imagery"] == ["landsat"]


class TestTheTrendRule:
    """The JSON says which rule judged the zones' Landsat trend, and what each zone's
    cells showed, so the API can say it too."""

    def test_the_rule_and_level_are_recorded(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B",
            trend_rule="significance", trend_alpha=0.01,
        )  # fmt: skip
        assert (data["trend_rule"], data["trend_alpha"]) == ("significance", 0.01)

    def test_by_default_the_significance_rule_at_five_percent(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert (data["trend_rule"], data["trend_alpha"]) == ("significance", 0.05)

    def test_each_zone_records_what_its_cells_showed(self):
        from groundshift.core.imagery.mann_kendall import TrendTest
        from groundshift.models.zone_trend import ZoneTrend

        opportunity = _fake_opportunity()
        test = TrendTest(s=30, variance=1.0, factor=1.0, z=2.1, p=0.036, slope=0.001, years=39)
        opportunity.zones[0].trend = ZoneTrend(0.0012, 0.0004, test)
        data = _build_result_data("coffee", "ethiopia", opportunity, gcms=GCMS, baseline="B")
        assert data["zones"][0]["trend"] == {"slope": 0.0012, "floor": 0.0004, "p": 0.036}
        assert data["zones"][1]["trend"] is None

    def test_export_judges_by_the_rule_asked_for(self, tmp_path):
        from unittest.mock import patch

        from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector

        with patch("scripts.export_emerging.GainZoneDetector", wraps=GainZoneDetector) as gain:
            _, data = _export_with(tmp_path, trend_rule="size", trend_alpha=None)
        assert gain.call_args.kwargs == {"trend_rule": "size", "alpha": 0.05}
        assert data["trend_rule"] == "size"

    def test_export_judges_by_the_test_unless_asked_otherwise(self, tmp_path):
        from unittest.mock import patch

        from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector

        with patch("scripts.export_emerging.GainZoneDetector", wraps=GainZoneDetector) as gain:
            _, data = _export_with(tmp_path)
        assert gain.call_args.kwargs == {"trend_rule": "significance", "alpha": 0.05}
        assert (data["trend_rule"], data["trend_alpha"]) == ("significance", 0.05)

    def test_the_script_passes_the_default_rule_when_none_is_given(self, monkeypatch, tmp_path):
        import sys

        import scripts.export_emerging as module

        seen = {}
        monkeypatch.setattr(module, "export_emerging", lambda *a, **k: seen.update(k) or tmp_path)
        argv = ["export_emerging", "--crop", "coffee", "--region", "ethiopia"]
        monkeypatch.setattr(sys, "argv", [*argv, "--imagery", "landsat"])
        module.main()
        assert (seen["trend_rule"], seen["trend_alpha"]) == ("significance", None)

    def test_without_restrend_the_json_says_no_rain_was_taken_out(self):
        data = _build_result_data(
            "coffee", "ethiopia", _fake_opportunity(), gcms=GCMS, baseline="B"
        )
        assert data["restrend"] is None

    def test_export_with_rain_taken_out_judges_the_residuals(self, tmp_path):
        from unittest.mock import patch

        from groundshift.core.imagery.restrend import RainChoice

        seen = {}

        def fake(describe_result, region, choice, alpha):
            seen.update(region=region, choice=choice, alpha=alpha)
            return describe_result

        with patch("scripts.export_emerging.without_rain", side_effect=fake):
            _, data = _export_with(tmp_path, restrend=RainChoice("best", "log"))
        assert seen == {"region": "ethiopia", "choice": RainChoice("best", "log"), "alpha": 0.05}
        assert data["restrend"].startswith("RESTREND: each cell's yearly NDVI less")
        assert "the log of" in data["restrend"]

    def test_the_script_passes_restrend_and_its_choices(self, monkeypatch, tmp_path):
        import sys

        import pytest

        import scripts.export_emerging as module
        from groundshift.core.imagery.restrend import RainChoice

        seen = {}
        monkeypatch.setattr(module, "export_emerging", lambda *a, **k: seen.update(k) or tmp_path)
        argv = [
            "export_emerging",
            "--crop",
            "coffee",
            "--region",
            "ethiopia",
            "--imagery",
            "landsat",
        ]
        monkeypatch.setattr(sys, "argv", [*argv, "--restrend", "--rain-fit", "log"])
        module.main()
        assert seen["restrend"] == RainChoice("year", "log")
        monkeypatch.setattr(sys, "argv", argv)
        module.main()
        assert seen["restrend"] is None
        monkeypatch.setattr(sys, "argv", [*argv, "--rain-window", "best"])
        with pytest.raises(SystemExit, match="add --restrend"):
            module.main()

    def test_the_script_takes_and_checks_the_clis_choice(self, monkeypatch, tmp_path):
        import sys

        import pytest

        import scripts.export_emerging as module

        seen = {}
        monkeypatch.setattr(module, "export_emerging", lambda *a, **k: seen.update(k) or tmp_path)
        argv = ["export_emerging", "--crop", "coffee", "--region", "ethiopia"]
        monkeypatch.setattr(
            sys,
            "argv",
            [*argv, "--imagery", "landsat", "--trend-rule", "both", "--trend-alpha", "0.1"],
        )
        module.main()
        assert (seen["trend_rule"], seen["trend_alpha"]) == ("both", 0.1)
        monkeypatch.setattr(sys, "argv", [*argv, "--trend-rule", "size"])
        with pytest.raises(SystemExit, match="--imagery landsat"):
            module.main()

    def test_the_script_names_the_default_rule_it_could_not_serve(self, monkeypatch):
        import sys

        import pytest

        import scripts.export_emerging as module

        def no_years(*args, **kwargs):
            raise ValueError("the significance rule reads each year's NDVI")

        monkeypatch.setattr(module, "export_emerging", no_years)
        argv = ["export_emerging", "--crop", "coffee", "--region", "ethiopia"]
        monkeypatch.setattr(sys, "argv", [*argv, "--imagery", "landsat"])
        with pytest.raises(SystemExit, match=r"^--trend-rule significance \(the default\): "):
            module.main()
