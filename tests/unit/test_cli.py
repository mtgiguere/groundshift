import math
from collections import Counter
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from groundshift.cli import build_arg_parser, run_describe, run_predict, run_prescribe
from groundshift.models.describe_result import DescribeResult
from groundshift.models.divergence_result import DivergenceResult
from groundshift.models.loss_zone import LossZone, LossZoneResult
from groundshift.models.opportunity_zone import OpportunityZone, OpportunityZoneResult
from groundshift.models.predict_result import PredictProjection, PredictResult
from groundshift.models.prescribe_result import ChangeProjection, PrescribeResult
from groundshift.models.suitability_result import SuitabilityResult

# ---------------------------------------------------------------------------
# Shared fake data helpers
# ---------------------------------------------------------------------------


def _fake_suitability() -> SuitabilityResult:
    score = xr.DataArray(np.array([[0.5, 0.8], [0.3, 0.6]]))
    return SuitabilityResult(score=score, confidence=score)


def _fake_describe_result(with_divergence: bool = False) -> DescribeResult:
    suitability = _fake_suitability()
    divergence = None
    if with_divergence:
        surface = xr.DataArray(np.array([[0.1, -0.2], [0.3, -0.1]]))
        divergence = DivergenceResult(surface=surface)
    return DescribeResult(suitability=suitability, divergence=divergence)


def _fake_predict_result() -> PredictResult:
    return PredictResult(
        projections=[
            PredictProjection("ssp245", 2040, _fake_suitability()),
            PredictProjection("ssp585", 2100, _fake_suitability()),
        ]
    )


def _fake_prescribe_result() -> PrescribeResult:
    delta = xr.DataArray(np.array([[0.1, -0.2], [0.3, -0.1]]))
    return PrescribeResult(
        change_projections=[
            ChangeProjection("ssp245", 2040, delta),
            ChangeProjection("ssp585", 2100, delta * -1),
        ]
    )


def _fake_opportunity_zone_result() -> OpportunityZoneResult:
    mask = xr.DataArray(np.array([[True, False], [True, False]]))
    return OpportunityZoneResult(
        zones=[
            OpportunityZone("ssp245", 2040, mask, "low"),
            OpportunityZone("ssp585", 2100, mask, "low"),
        ]
    )


def _fake_loss_zone_result() -> LossZoneResult:
    mask = xr.DataArray(np.array([[False, True], [False, True]]))
    return LossZoneResult(
        zones=[
            LossZone("ssp245", 2040, mask, "low"),
            LossZone("ssp585", 2100, mask, "low"),
        ]
    )


# ---------------------------------------------------------------------------
# Argument parser tests
# ---------------------------------------------------------------------------


def test_run_parses_required_arguments():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
    )
    assert args.crop == "coffee"
    assert args.region == "ethiopia"
    assert args.phase == "describe"


def test_run_missing_crop_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--region", "ethiopia", "--phase", "describe"])


def test_run_missing_region_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--crop", "coffee", "--phase", "describe"])


def test_run_missing_phase_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--crop", "coffee", "--region", "ethiopia"])


def test_predict_phase_is_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "predict"]
    )
    assert args.phase == "predict"


def test_prescribe_phase_is_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "prescribe"]
    )
    assert args.phase == "prescribe"


def test_run_invalid_phase_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "invalid"])


def test_source_defaults_to_worldclim():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
    )
    assert args.source == "worldclim"


def test_source_era5_is_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "run",
            "--crop",
            "coffee",
            "--region",
            "ethiopia",
            "--phase",
            "describe",
            "--source",
            "era5",
        ]
    )
    assert args.source == "era5"


def test_source_invalid_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--crop",
                "coffee",
                "--region",
                "ethiopia",
                "--phase",
                "describe",
                "--source",
                "foobar",
            ]
        )


def test_imagery_defaults_to_none():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
    )
    assert args.imagery is None


def test_imagery_sentinel2_is_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "run",
            "--crop",
            "coffee",
            "--region",
            "ethiopia",
            "--phase",
            "describe",
            "--imagery",
            "sentinel2",
        ]
    )
    assert args.imagery == ["sentinel2"]


def test_imagery_landsat_is_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "run",
            "--crop",
            "coffee",
            "--region",
            "ethiopia",
            "--phase",
            "describe",
            "--imagery",
            "landsat",
        ]
    )
    assert args.imagery == ["landsat"]


def test_imagery_both_values_accepted():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "run",
            "--crop",
            "coffee",
            "--region",
            "ethiopia",
            "--phase",
            "describe",
            "--imagery",
            "sentinel2",
            "landsat",
        ]
    )
    assert set(args.imagery) == {"sentinel2", "landsat"}


def test_imagery_invalid_exits_with_error():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--crop",
                "coffee",
                "--region",
                "ethiopia",
                "--phase",
                "describe",
                "--imagery",
                "foobar",
            ]
        )


def test_no_gcm_parses_as_none_so_describe_can_tell_one_was_given():
    # Predict and prescribe then use DEFAULT_GCMS (TestOptionsAPhaseDoesNotRead).
    args = build_arg_parser().parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "predict"]
    )
    assert args.gcm is None


def test_gcm_accepts_the_users_own_choice_of_models():
    args = build_arg_parser().parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "predict"]
        + ["--gcm", "MRI-ESM2-0", "MIROC6"]
    )
    assert args.gcm == ["MRI-ESM2-0", "MIROC6"]


def test_gaez_defaults_to_off():
    args = build_arg_parser().parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
    )
    assert args.gaez is False


def test_gaez_flag_turns_the_comparison_on():
    args = build_arg_parser().parse_args(
        ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe", "--gaez"]
    )
    assert args.gaez is True


# ---------------------------------------------------------------------------
# run_describe execution tests
# ---------------------------------------------------------------------------


class TestRunDescribe:
    def _args(self, crop="coffee", region="ethiopia", source="worldclim", imagery=None, gaez=False):
        argv = [
            "run",
            "--crop",
            crop,
            "--region",
            region,
            "--phase",
            "describe",
            "--source",
            source,
        ]
        if imagery:
            argv += ["--imagery"] + (imagery if isinstance(imagery, list) else [imagery])
        if gaez:
            argv += ["--gaez"]
        return build_arg_parser().parse_args(argv)

    def test_unknown_region_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Unknown region"):
            run_describe(self._args(region="nowhere_land"))

    def test_missing_profile_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Crop profile not found"):
            run_describe(self._args(crop="no_such_crop_xyz"))

    def test_happy_path_prints_describe_header(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args())
        out = capsys.readouterr().out
        assert "Describe phase" in out
        assert "coffee" in out
        assert "ethiopia" in out

    def test_happy_path_prints_score_summary(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args())
        out = capsys.readouterr().out
        assert "score:" in out
        assert "min=" in out

    def test_divergence_line_printed_when_present(self, capsys):
        with patch(
            "groundshift.cli.DescribePhaseRunner.run",
            return_value=_fake_describe_result(with_divergence=True),
        ):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args())
        out = capsys.readouterr().out
        assert "divergence" in out

    def test_divergence_line_prints_on_a_windows_cp1252_console(self, capsys):
        # Piped output on Windows is cp1252, which has no U+2212 minus sign.
        with patch(
            "groundshift.cli.DescribePhaseRunner.run",
            return_value=_fake_describe_result(with_divergence=True),
        ):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args())
        out = capsys.readouterr().out
        line = next(line for line in out.splitlines() if "divergence" in line)
        line.encode("cp1252")
        assert "(climate - observed)" in line

    def test_era5_source_accepted(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(source="era5"))
        assert "Describe phase" in capsys.readouterr().out

    def test_landsat_imagery_prints_trend_line(self, capsys):
        result = _fake_describe_result()
        slope = xr.DataArray(np.array([[-0.002, 0.001], [0.003, -0.001]]))
        from groundshift.models.trend_result import TrendResult

        result.trend = TrendResult(slope=slope)
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(imagery=["landsat"]))
        assert "trend" in capsys.readouterr().out.lower()

    def test_the_trend_is_counted_on_the_regions_scored_cells(self, capsys):
        # The Landsat file covers the region's whole box (Ethiopia's takes in parts
        # of its neighbours: 18,000 cells against 6,015 scored), as the divergence
        # is reported on the score's cells.
        from groundshift.models.trend_result import TrendResult

        result = _fake_describe_result()
        score = xr.DataArray(np.array([[0.5, np.nan], [0.3, 0.6]]))
        result.suitability = SuitabilityResult(score=score, confidence=score)
        result.trend = TrendResult(slope=xr.DataArray(np.array([[-0.002, 0.009], [0.003, -0.001]])))
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(imagery=["landsat"]))
        out = capsys.readouterr().out
        assert "mean=+0.0000  declining=2  improving=1 of the region's scored cells" in out

    def test_both_imagery_sources_print_divergence_and_trend(self, capsys):
        from groundshift.models.divergence_result import DivergenceResult
        from groundshift.models.trend_result import TrendResult

        result = _fake_describe_result()
        result.divergence = DivergenceResult(
            surface=xr.DataArray(np.array([[0.1, -0.2], [0.3, -0.1]]))
        )
        result.trend = TrendResult(slope=xr.DataArray(np.array([[-0.002, 0.001], [0.003, -0.001]])))
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(imagery=["sentinel2", "landsat"]))
        out = capsys.readouterr().out
        assert "divergence" in out.lower()
        assert "trend" in out.lower()

    def test_climate_source_lacking_a_profile_variable_raises_a_clear_system_exit(self):
        # e.g. maize scores warmest-quarter temperature, which ERA5 does not provide.
        from groundshift.core.envelope.climate_source import UnsupportedVariableError

        with patch(
            "groundshift.cli.DescribePhaseRunner.run",
            side_effect=UnsupportedVariableError("'warmest_quarter_temp_c' — known variables: []"),
        ):
            with pytest.raises(SystemExit, match="era5.*warmest_quarter_temp_c"):
                run_describe(self._args(crop="maize", source="era5"))

    # --- GAEZ v5 reference comparison ---

    def _run_with_comparison(self, comparison, climate=None, **arg_overrides):
        result = _fake_describe_result()
        result.gaez_comparison = comparison
        result.gaez_climate_comparison = climate
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(gaez=True, **arg_overrides))

    def test_gaez_flag_gives_the_runner_a_gaez_source(self):
        from groundshift.core.reference.gaez_source import GaezSource

        with patch("groundshift.cli.DescribePhaseRunner") as runner_cls:
            runner_cls.return_value.run.return_value = _fake_describe_result()
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args(gaez=True))
        assert isinstance(runner_cls.call_args.kwargs["gaez_source"], GaezSource)
        # and GAEZ's climate-only layer, read from its agro-climatic module
        climate = runner_cls.call_args.kwargs["gaez_climate_source"]
        assert climate.filename("WHEA").startswith("GAEZ-V5.RES02-FC0.")

    def test_without_gaez_flag_the_runner_gets_no_gaez_source(self):
        with patch("groundshift.cli.DescribePhaseRunner") as runner_cls:
            runner_cls.return_value.run.return_value = _fake_describe_result()
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(self._args())
        assert runner_cls.call_args.kwargs["gaez_source"] is None
        assert runner_cls.call_args.kwargs["gaez_climate_source"] is None

    def test_both_gaez_references_print_labelled(self, capsys):
        from groundshift.models.gaez_comparison_result import GaezComparisonResult

        def comparison(r, diff):
            return GaezComparisonResult(
                surface=xr.DataArray(np.zeros((2, 2))),
                n_cells=4,
                mean_difference=diff,
                mean_absolute_difference=abs(diff),
                correlation=r,
            )

        self._run_with_comparison(comparison(0.57, 0.213), climate=comparison(0.641, 0.063))
        lines = capsys.readouterr().out.splitlines()
        soil = next(line for line in lines if "soil and terrain included" in line)
        climate = next(line for line in lines if "climate only" in line)
        assert "r=0.570" in soil and "mean diff=+0.213" in soil
        assert "r=0.641" in climate and "mean diff=+0.063" in climate

    def test_gaez_comparison_line_shows_correlation_and_differences(self, capsys):
        from groundshift.models.gaez_comparison_result import GaezComparisonResult

        comparison = GaezComparisonResult(
            surface=xr.DataArray(np.zeros((2, 2))),
            n_cells=4,
            mean_difference=0.123,
            mean_absolute_difference=0.2,
            correlation=0.61,
        )
        self._run_with_comparison(comparison)
        out = capsys.readouterr().out
        assert "GAEZ v5" in out
        assert "r=0.610" in out
        assert "mean diff=+0.123" in out
        assert "mean |diff|=0.200" in out
        assert "4 cells" in out

    def test_gaez_comparison_line_prints_on_a_windows_cp1252_console(self, capsys):
        # Piped output on Windows is cp1252, which has no U+2212 minus sign.
        # A real run crashed with UnicodeEncodeError before this was fixed.
        from groundshift.models.gaez_comparison_result import GaezComparisonResult

        comparison = GaezComparisonResult(
            surface=xr.DataArray(np.zeros((2, 2))),
            n_cells=4,
            mean_difference=-0.1,
            mean_absolute_difference=0.2,
            correlation=0.5,
        )
        self._run_with_comparison(comparison, climate=comparison)
        capsys.readouterr().out.encode("cp1252")

    def test_gaez_comparison_with_no_overlapping_cells_says_so(self, capsys):
        from groundshift.models.gaez_comparison_result import GaezComparisonResult

        nan = float("nan")
        comparison = GaezComparisonResult(
            surface=xr.DataArray(np.full((2, 2), np.nan)),
            n_cells=0,
            mean_difference=nan,
            mean_absolute_difference=nan,
            correlation=nan,
        )
        self._run_with_comparison(comparison)
        out = capsys.readouterr().out
        assert "no cells where both have a value" in out
        assert "nan" not in out

    def test_undefined_gaez_correlation_prints_as_not_available(self, capsys):
        # e.g. a region where Groundshift scores every cell the same: r is undefined.
        from groundshift.models.gaez_comparison_result import GaezComparisonResult

        comparison = GaezComparisonResult(
            surface=xr.DataArray(np.zeros((2, 2))),
            n_cells=4,
            mean_difference=0.1,
            mean_absolute_difference=0.1,
            correlation=float("nan"),
        )
        self._run_with_comparison(comparison)
        out = capsys.readouterr().out
        assert "r=n/a" in out
        assert "nan" not in out

    def test_gaez_flag_on_a_crop_gaez_does_not_model_says_so(self, capsys):
        self._run_with_comparison(None, crop="wine_grape")
        out = capsys.readouterr().out
        assert out.count("GAEZ v5 has no layer for this crop") == 2

    def test_missing_gaez_data_raises_system_exit_naming_the_ingest_script(self):
        from groundshift.core.reference.gaez_source import GaezDataNotFoundError

        with patch(
            "groundshift.cli.DescribePhaseRunner.run",
            side_effect=GaezDataNotFoundError("GAEZ v5 file not found: x.tif"),
        ):
            with pytest.raises(SystemExit, match="download_gaez.py"):
                run_describe(self._args(gaez=True))


# ---------------------------------------------------------------------------
# run_predict execution tests
# ---------------------------------------------------------------------------


class TestBaselineProvenance:
    def test_describe_names_the_baseline_climate(self, capsys):
        args = TestRunDescribe()._args()
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(args)
        assert (
            "  baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), "
            "1981-2000 average (10m)"
        ) in capsys.readouterr().out

    @pytest.mark.parametrize("period", ["1970-2000", "1981-2000"])
    def test_every_worldclim_baseline_holds_worldclims_humidity_and_says_so(self, period):
        # WorldClim's historical weather has no vapour pressure: every baseline reads
        # relative humidity from the 1970-2000 normals (core/envelope/humidity.py).
        from groundshift.cli import baseline_source

        source, _ = baseline_source(period)
        held = "relative humidity from WorldClim 2.1 vapour pressure"
        assert held in source.provenance_for(["relative_humidity_fraction"])
        assert held not in source.provenance_for(["altitude_m"])

    @pytest.mark.parametrize("period", ["1970-2000", "1981-2000"])
    def test_every_worldclim_baseline_computes_the_runs_et0_and_says_how(self, period):
        # Penman-Monteith by default (climate_variables.yaml), its radiation, wind and
        # humidity held at the 1970-2000 normals for every period (core/envelope/et0.py).
        from groundshift.cli import baseline_source

        source, _ = baseline_source(period)
        named = source.provenance_for(["reference_et0"])
        assert "; ET0 by Penman-Monteith (FAO-56 Eq. 6; " in named
        assert named.count("Penman-Monteith") == 1
        assert "read as measured at 10 m" in named
        assert "held for every period" in named
        assert "Penman-Monteith" not in source.provenance_for(["altitude_m"])

    def test_projections_compute_the_same_et0_as_the_baseline(self):
        from groundshift.cli import baseline_source, future_source

        baseline, _ = baseline_source()
        future = future_source(["MIROC6"])
        named = baseline.provenance_for(["reference_et0"])
        et0 = named[named.index("ET0 by ") :]
        assert et0.startswith("ET0 by Penman-Monteith")
        assert future.provenance_for(["reference_et0"]).endswith(et0)

    def test_describe_names_the_et0_a_crop_reads(self, capsys):
        args = TestRunDescribe()._args()
        args.crop = "coffee"
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(args)
        baseline = next(
            line for line in capsys.readouterr().out.splitlines() if line.startswith("  baseline:")
        )
        assert "; ET0 by Penman-Monteith (FAO-56 Eq. 6; " in baseline
        assert baseline.count("ET0 by") == 1

    def test_describe_names_the_humidity_a_crop_scores(self, capsys):
        args = TestRunDescribe()._args()
        args.crop = "cacao"
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(args)
        baseline = next(
            line for line in capsys.readouterr().out.splitlines() if line.startswith("  baseline:")
        )
        assert "relative humidity from WorldClim 2.1 vapour pressure" in baseline

    def test_prescribe_names_the_baseline_it_measures_change_from(self, capsys):
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()),
            patch(
                "groundshift.cli.PrescribePhaseRunner.run", return_value=_fake_prescribe_result()
            ),
        ):
            run_prescribe(TestRunPrescribe()._args())
        assert (
            "  baseline: WorldClim 2.1 historical monthly weather (CRU-TS 4.06), "
            "1981-2000 average (10m)"
        ) in capsys.readouterr().out


def _describe_argv(*extra: str) -> list[str]:
    return ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe", *extra]


class TestBaselineChoice:
    """--baseline picks the period the current climate is averaged over.

    Default 1981-2000, GAEZ v5's historical period (FAO's choice, followed
    where we had no better basis); 1970-2000 is WorldClim's published normals.
    """

    def test_default_is_none_so_each_source_can_resolve_its_own(self):
        assert build_arg_parser().parse_args(_describe_argv()).baseline is None

    @pytest.mark.parametrize("period", ["1970-2000", "1981-2000", "2001-2020", "1991-2020"])
    def test_periods_within_the_data_are_accepted(self, period):
        args = build_arg_parser().parse_args(_describe_argv("--baseline", period))
        assert args.baseline == period

    @pytest.mark.parametrize("period", ["1950-1980", "2001-2025", "recent"])
    def test_periods_outside_the_data_are_refused(self, period):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(_describe_argv("--baseline", period))

    def test_1970_2000_is_worldclims_published_normals(self, capsys):
        args = build_arg_parser().parse_args(_describe_argv("--baseline", "1970-2000"))
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(args)
        assert "  baseline: WorldClim 2.1 monthly climate normals, 1970-2000 average (10m)" in (
            capsys.readouterr().out
        )

    def test_describe_scores_over_the_chosen_period(self):
        args = build_arg_parser().parse_args(_describe_argv("--baseline", "2001-2020"))
        with (
            patch("groundshift.cli.DescribePhaseRunner") as runner_cls,
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            runner_cls.return_value.run.return_value = _fake_describe_result()
            run_describe(args)
        source = runner_cls.call_args.args[0]
        assert "2001-2020 average" in source.provenance()
        time_range = runner_cls.return_value.run.call_args.args[2]
        assert (time_range.start.year, time_range.end.year) == (2001, 2020)

    def test_prescribe_measures_change_from_the_chosen_period(self, capsys):
        args = TestRunPrescribe()._args()
        args.baseline = "2001-2020"
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()),
            patch(
                "groundshift.cli.PrescribePhaseRunner.run", return_value=_fake_prescribe_result()
            ),
        ):
            run_prescribe(args)
        assert "2001-2020 average" in capsys.readouterr().out

    def test_describe_missing_baseline_files_exit_with_the_download_command(self):
        missing = FileNotFoundError("WorldClim monthly file not found: x\nRun: python dl.py")
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", side_effect=missing),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            with pytest.raises(SystemExit, match="Run: python dl.py"):
                run_describe(build_arg_parser().parse_args(_describe_argv()))

    def test_prescribe_missing_baseline_files_exit_with_the_download_command(self):
        missing = FileNotFoundError("WorldClim monthly file not found: x\nRun: python dl.py")
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch("groundshift.cli.DescribePhaseRunner.run", side_effect=missing),
        ):
            with pytest.raises(SystemExit, match="Run: python dl.py"):
                run_prescribe(TestRunPrescribe()._args())

    def test_era5_refuses_a_baseline_period(self):
        # ERA5's period is fixed when its files are built; silently ignoring
        # --baseline would print a period the user did not get.
        args = build_arg_parser().parse_args(
            _describe_argv("--source", "era5", "--baseline", "1981-2000")
        )
        with pytest.raises(SystemExit, match="--baseline applies to --source worldclim"):
            run_describe(args)


_ORG_MANIFEST = """\
dataset: Example national gridded climate v2
period: 1991-2020
citation: Example Met Agency (2024)
files:
  tmin: tmin_{month}.tif
  tmax: tmax_{month}.tif
  prec: prec_{month}.tif
units:
  temperature: degC
  precipitation: mm/month
"""


class TestOwnDataBaseline:
    """--baseline path/to/manifest.yaml: an organisation's own monthly climate."""

    def _manifest(self, tmp_path, text=_ORG_MANIFEST):
        path = tmp_path / "manifest.yaml"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_an_existing_manifest_is_accepted(self, tmp_path):
        path = self._manifest(tmp_path)
        assert build_arg_parser().parse_args(_describe_argv("--baseline", path)).baseline == path

    def test_a_missing_manifest_is_refused(self, tmp_path):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(_describe_argv("--baseline", str(tmp_path / "nope.yaml")))

    def test_describe_scores_the_organisations_data_over_its_period(self, tmp_path):
        args = build_arg_parser().parse_args(_describe_argv("--baseline", self._manifest(tmp_path)))
        with (
            patch("groundshift.cli.DescribePhaseRunner") as runner_cls,
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            runner_cls.return_value.run.return_value = _fake_describe_result()
            run_describe(args)
        source = runner_cls.call_args.args[0]
        provenance = source.provenance()
        assert provenance.startswith("Example national gridded climate v2, 1991-2020 average")
        assert "dry_months:" in provenance
        assert "altitude from WorldClim 2.1 elevation" in provenance
        time_range = runner_cls.return_value.run.call_args.args[2]
        assert (time_range.start.year, time_range.end.year) == (1991, 2020)

    def test_an_invalid_manifest_exits_with_the_reason(self, tmp_path):
        path = self._manifest(tmp_path, _ORG_MANIFEST.replace("citation:", "source:"))
        with pytest.raises(SystemExit, match="citation"):
            run_describe(build_arg_parser().parse_args(_describe_argv("--baseline", path)))

    def test_bad_data_exits_with_the_reason_in_describe(self, tmp_path):
        from groundshift.core.envelope.manifest_provider import ManifestError

        args = build_arg_parser().parse_args(_describe_argv("--baseline", self._manifest(tmp_path)))
        with (
            patch(
                "groundshift.cli.DescribePhaseRunner.run",
                side_effect=ManifestError("tmin and tmax may be swapped"),
            ),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            with pytest.raises(SystemExit, match="swapped"):
                run_describe(args)

    def test_bad_data_exits_with_the_reason_in_prescribe(self, tmp_path):
        from groundshift.core.envelope.manifest_provider import ManifestError

        args = TestRunPrescribe()._args()
        args.baseline = self._manifest(tmp_path)
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch(
                "groundshift.cli.DescribePhaseRunner.run",
                side_effect=ManifestError("does not cover the region"),
            ),
        ):
            with pytest.raises(SystemExit, match="does not cover"):
                run_prescribe(args)


class TestWaterRegime:
    """Rain-fed (default) and irrigated runs are separate questions."""

    def _describe(self, crop, capsys, *extra, runner=None):
        argv = ["run", "--crop", crop, "--region", "ethiopia", "--phase", "describe", *extra]
        with (
            patch(
                "groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()
            ) as run,
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(build_arg_parser().parse_args(argv))
        return capsys.readouterr().out, run.call_args.args[0]

    def test_runs_are_rainfed_by_default_and_say_so(self, capsys):
        out, profile = self._describe("tea", capsys)
        assert "  water:   rain-fed (default; --water irrigated for irrigated farms)" in out
        assert "annual_precipitation_mm" in profile["climate_envelope"]["thresholds"]

    def test_a_crop_with_a_water_balance_is_judged_by_it_by_default_and_says_so(self, capsys):
        out, profile = self._describe("maize", capsys)
        envelope = profile["climate_envelope"]
        assert "water_balance" in envelope
        assert "annual_precipitation_mm" not in envelope["thresholds"]
        assert (
            "  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall "
            "judged by GAEZ v4's crop water balance, too much of it by GAEZ v4's agro-climatic "
            "constraints at low inputs (default; --rainfall annual for the profile's rainfall "
            "limits)"
        ) in out

    def test_a_perennial_says_its_growing_period_is_counted_on_the_reference_balance(self, capsys):
        # GAEZ publishes no crop water need for its perennials: cocoa's rain is judged by
        # the reference balance's growing period (Table 4-1), not a crop water balance.
        out, _ = self._describe("cacao", capsys)
        assert (
            "  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall "
            "judged by the growing period of GAEZ v4's reference water balance, too much of it "
            "by GAEZ v4's agro-climatic constraints at low inputs (default; --rainfall annual "
            "for the profile's rainfall limits)"
        ) in out

    def test_a_balance_without_the_constraints_keeps_the_upper_rainfall_limits(self):
        # A crop with GAEZ's water balance but not its wetness constraints (wheat, before
        # it took GAEZ's wheat types): its rainfall totals' upper limits judge too much rain.
        import copy

        from groundshift.cli import _PROFILES_DIR, _water_line
        from groundshift.core.envelope.water import for_water_regime
        from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

        wheat = copy.deepcopy(load_profile_from_yaml(_PROFILES_DIR / "wheat.yaml"))
        envelope = wheat["climate_envelope"]
        del envelope["agro_climatic_constraints"]
        for block in [envelope["winter_season"], *envelope["gaez_seasons"]]:
            del block["agro_climatic"]
        profile = for_water_regime(wheat, "rainfed")
        rain = profile["climate_envelope"]["thresholds"]["annual_precipitation_mm"]
        assert rain["viable_min"] == -math.inf and rain["viable_max"] == 1600.0
        argv = ["run", "--crop", "wheat", "--region", "ethiopia", "--phase", "describe"]
        assert _water_line(build_arg_parser().parse_args(argv), profile) == (
            "rain-fed (default; --water irrigated for irrigated farms); rainfall "
            "judged by GAEZ v4's crop water balance, too much of it by the upper limits of "
            "annual_precipitation_mm (default; --rainfall annual for the profile's rainfall "
            "limits)"
        )

    def test_an_irrigated_run_still_judges_a_long_wet_season_and_says_so(self, capsys):
        out, profile = self._describe("maize", capsys, "--water", "irrigated")
        assert profile["climate_envelope"]["agro_climatic_constraints"]["regime"] == "irrigated"
        assert (
            "  water:   irrigated (rainfall not scored; water supply not assessed); a long wet "
            "season judged by GAEZ v4's agro-climatic constraints for irrigated land at low "
            "inputs"
        ) in out


class TestInputLevel:
    """GAEZ's input level (low, intermediate, high) sets the agro-climatic losses."""

    def _describe(self, crop, capsys, *extra):
        return TestWaterRegime()._describe(crop, capsys, *extra)

    def test_inputs_are_low_by_default(self, capsys):
        _, profile = self._describe("maize", capsys)
        assert profile["climate_envelope"]["agro_climatic_constraints"]["input_level"] == "low"

    def test_another_input_level_is_used_and_said(self, capsys):
        out, profile = self._describe("maize", capsys, "--inputs", "high")
        assert profile["climate_envelope"]["agro_climatic_constraints"]["input_level"] == "high"
        assert "agro-climatic constraints at high inputs (--inputs high)" in out

    def test_an_input_level_for_a_crop_without_the_constraints_is_refused(self, capsys):
        with pytest.raises(SystemExit, match="agro-climatic constraints"):
            self._describe("tea", capsys, "--inputs", "high")

    def test_an_input_level_with_rainfall_limits_is_refused(self, capsys):
        # --rainfall annual drops the constraints: the input level would change nothing.
        with pytest.raises(SystemExit, match="--rainfall annual"):
            self._describe("maize", capsys, "--rainfall", "annual", "--inputs", "high")

    def test_an_unknown_input_level_is_refused_by_the_parser(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(
                ["run", "--crop", "wheat", "--region", "ethiopia", "--phase", "describe"]
                + ["--inputs", "medium"]
            )

    def test_the_constraints_and_their_caveat_are_described(self, capsys):
        out, _ = self._describe("maize", capsys)
        assert "  agro-climatic constraints: GAEZ v4 agro-climatic constraints (FAO & IIASA" in out
        assert "    - agro-climatic constraints: GAEZ's loss ratings are expert judgements" in out

    def test_rainfall_limits_can_be_chosen_instead_and_the_run_says_so(self, capsys):
        out, profile = self._describe("wheat", capsys, "--rainfall", "annual")
        envelope = profile["climate_envelope"]
        assert "water_balance" not in envelope
        assert "annual_precipitation_mm" in envelope["thresholds"]
        assert (
            "  water:   rain-fed (default; --water irrigated for irrigated farms); rainfall "
            "judged by the profile's rainfall limits (--rainfall annual)"
        ) in out

    def test_the_balance_cannot_be_asked_of_a_crop_without_one(self, capsys):
        with pytest.raises(SystemExit, match="no water_balance"):
            self._describe("tea", capsys, "--rainfall", "balance")

    def test_an_irrigated_run_takes_no_rainfall_method(self, capsys):
        with pytest.raises(SystemExit, match="rain-fed"):
            self._describe("wheat", capsys, "--water", "irrigated", "--rainfall", "annual")

    def test_an_unknown_rainfall_method_is_refused_by_the_parser(self):
        argv = ["run", "--crop", "wheat", "--region", "ethiopia", "--rainfall", "monthly"]
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(argv)

    def test_the_water_balance_is_described_once_with_its_caveat(self, capsys):
        out, _ = self._describe("wheat", capsys)
        assert out.count("  water balance: GAEZ v4 crop water balance (FAO & IIASA 2021") == 1
        assert out.count("    - water balance: rain is the month's total spread evenly") == 1
        # The run's ET0 caveat, once, for the balance, the growing period and the snow.
        assert out.count("    - ET0: solar radiation, wind and relative humidity are held") == 1
        assert (
            "  winter season: " in out and "water: GAEZ v4 crop water balance, winter wheat" in out
        )

    def test_an_irrigated_run_scores_without_rainfall_and_says_so(self, capsys):
        out, profile = self._describe("wheat", capsys, "--water", "irrigated")
        assert "  water:   irrigated (rainfall not scored; water supply not assessed)" in out
        assert "annual_precipitation_mm" not in profile["climate_envelope"]["thresholds"]
        assert "    - water supply: not scored (irrigated run" in out

    def test_an_irrigated_run_refuses_the_rainfed_gaez_comparison(self, capsys):
        with pytest.raises(SystemExit, match="rain-fed"):
            self._describe("wheat", capsys, "--water", "irrigated", "--gaez")

    def test_an_anchor_of_the_other_regime_says_why_it_was_not_judged(self, capsys):
        grid = xr.DataArray(
            np.full((3, 3), 0.5),
            dims=("y", "x"),
            coords={"y": [32.0, 30.0, 28.0], "x": [73.0, 75.0, 77.0]},
        )
        result = DescribeResult(suitability=SuitabilityResult(score=grid, confidence=grid))
        argv = ["run", "--crop", "wheat", "--region", "ethiopia", "--phase", "describe"]
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            run_describe(build_arg_parser().parse_args(argv))
        out = capsys.readouterr().out
        assert "Punjab — Pakistan / Northwest India: not judged (irrigated anchor: " in out

    def test_an_unknown_regime_is_refused_by_the_parser(self):
        with pytest.raises(SystemExit):
            build_arg_parser().parse_args(
                [
                    "run",
                    "--crop",
                    "wheat",
                    "--region",
                    "ethiopia",
                    "--phase",
                    "describe",
                    "--water",
                    "sprinkled",
                ]
            )

    def test_predict_scores_under_the_chosen_regime(self, capsys):
        argv = [
            "run",
            "--crop",
            "wheat",
            "--region",
            "ethiopia",
            "--phase",
            "predict",
            "--water",
            "irrigated",
        ]
        with patch(
            "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
        ) as run:
            run_predict(build_arg_parser().parse_args(argv))
        assert (
            "annual_precipitation_mm" not in run.call_args.args[0]["climate_envelope"]["thresholds"]
        )
        assert "  water:   irrigated" in capsys.readouterr().out

    def test_predict_judges_water_the_chosen_way(self, capsys):
        argv = ["run", "--crop", "wheat", "--region", "ethiopia", "--phase", "predict"]
        with patch(
            "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
        ) as run:
            run_predict(build_arg_parser().parse_args([*argv, "--rainfall", "annual"]))
        assert "water_balance" not in run.call_args.args[0]["climate_envelope"]
        assert "(--rainfall annual)" in capsys.readouterr().out


class TestCaveats:
    """Every result says what might not be true: uncited limits, limits not
    scored, unusual values, method weaknesses."""

    def _describe(self, crop, capsys):
        argv = ["run", "--crop", crop, "--region", "ethiopia", "--phase", "describe"]
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            run_describe(build_arg_parser().parse_args(argv))
        return capsys.readouterr().out

    def test_describe_lists_uncited_limits_and_limits_not_scored(self, capsys):
        out = self._describe("olive", capsys)
        assert "  caveats:" in out
        assert "    - altitude_m: no cited source for these limits (unrevised profile" in out
        assert "    - frost: not scored (trees are killed near -10 °C" in out

    def test_describe_lists_the_method_caveat_of_a_scored_variable(self, capsys):
        out = self._describe("coffee", capsys)
        # Dry months read the run's ET0 (Penman-Monteith by default): its caveat, once.
        assert "    - ET0: solar radiation, wind and relative humidity are held" in out

    def test_describe_states_how_a_growing_season_is_scored(self):
        # FAO Ecocrop's wheat season (Triticum aestivum, id 2114), as wheat.yaml had it
        # before GAEZ's spring wheat replaced it.
        from groundshift.cli import _season_lines

        ecocrop = {
            "method": "ecocrop",
            "crop_cycle_days": {"min": 90, "max": 250},
            "mean_temp_c": {
                "viable_min": 5.0, "optimal_min": 15.0, "optimal_max": 23.0, "viable_max": 27.0,
            },
            "killing_temp_c": -20.0,
        }  # fmt: skip
        lines = _season_lines({"climate_envelope": {"growing_season": ecocrop}})
        assert lines[0].startswith(
            "growing season: FAO Ecocrop planting-window score (Recocrop, Hijmans)"
        )

    def test_describe_states_how_a_winter_season_is_scored_and_that_the_best_counts(self, capsys):
        out = self._describe("wheat", capsys)
        assert "  winter season: GAEZ v4 winter-crop test (FAO & IIASA 2021)" in out
        assert "  sub-tropical wheat: GAEZ v4 sub-tropical wheat (FAO & IIASA 2021" in out
        assert "  spring wheat: GAEZ v4 spring wheat (FAO & IIASA 2021" in out
        assert (
            "  seasons: each cell scores the best of its seasons, as GAEZ v4 scores a crop by "
            'the best of its types (Table 4-3, e.g. "Maize (best of lmze, hmze and tmze)")'
        ) in out
        assert "    - winter season: daily values are interpolated from monthly means" in out
        assert (
            "    - sub-tropical wheat / spring wheat / tropical highland wheat, 100-145 days / "
            "tropical highland wheat, 160-190 days: daily values are interpolated from monthly "
            "means"
        ) in out

    def test_a_profile_without_a_growing_season_prints_no_season_line(self, capsys):
        assert "growing season:" not in self._describe("tea", capsys)

    def test_any_two_seasons_say_the_best_counts(self):
        import yaml

        from groundshift.cli import _PROFILES_DIR, _season_lines

        wheat = yaml.safe_load((_PROFILES_DIR / "wheat.yaml").read_text(encoding="utf-8"))
        seasons = wheat["climate_envelope"]
        for kept in (("winter_season", "gaez_seasons"), ("winter_season",)):
            profile = {"climate_envelope": {k: seasons[k] for k in kept}}
            best = [line for line in _season_lines(profile) if line.startswith("seasons:")]
            assert len(best) == (1 if len(kept) > 1 else 0)

    def test_provenance_names_only_the_crops_own_derived_variables(self, capsys):
        wheat = self._describe("wheat", capsys)
        assert "; frost_index: air frost index" in wheat
        assert "growing_season_temp_c:" not in wheat
        grape = self._describe("wine_grape", capsys)
        assert "; growing_season_temp_c: mean (tmin + tmax) / 2" in grape
        assert "frost_index:" not in grape
        assert "dry_months:" not in grape  # no shipped profile reads it now
        assert "altitude from" not in grape

    def test_a_profile_without_caveats_says_none(self, capsys):
        assert "  caveats: none" in self._describe("tea", capsys)

    def test_predict_lists_caveats(self, capsys):
        argv = ["run", "--crop", "olive", "--region", "ethiopia", "--phase", "predict"]
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(build_arg_parser().parse_args(argv))
        assert "altitude_m: no cited source for these limits" in capsys.readouterr().out

    def test_prescribe_lists_caveats(self, capsys):
        args = TestRunPrescribe()._args()
        args.crop = "cacao"
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()),
            patch(
                "groundshift.cli.PrescribePhaseRunner.run", return_value=_fake_prescribe_result()
            ),
        ):
            run_prescribe(args)
        assert "    - dry season: not scored" in capsys.readouterr().out


class TestCalculatorSettings:
    """Derived variables (dry months) are computed with the settings file's
    definitions, the same for baseline and projections, and every output
    states them."""

    @pytest.mark.parametrize("period", ["1970-2000", "1981-2000"])
    def test_every_worldclim_baseline_can_compute_dry_months(self, period):
        args = build_arg_parser().parse_args(_describe_argv("--baseline", period))
        with (
            patch("groundshift.cli.DescribePhaseRunner") as runner_cls,
            patch("groundshift.cli.load_anchors_from_profile", return_value=[]),
        ):
            runner_cls.return_value.run.return_value = _fake_describe_result()
            run_describe(args)
        source = runner_cls.call_args.args[0]
        assert "dry_months: months with rainfall below 0.5 × ET0" in source.provenance()

    def test_projections_use_the_same_calculators(self):
        from groundshift.core.envelope.calculators import load_calculators

        with patch("groundshift.cli.WorldClimFutureSource") as source_cls:
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                run_predict(TestRunPredict()._args())
        given = source_cls.call_args.kwargs["calculators"]
        assert {n: c.definition for n, c in given.items()} == {
            n: c.definition for n, c in load_calculators().items()
        }

    def test_predict_output_states_the_derived_definitions(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(TestRunPredict()._args(crop="wine_grape", gcm=["MIROC6"]))
        out = capsys.readouterr().out
        assert "1 model: MIROC6; " in out
        assert "; growing_season_temp_c: mean (tmin + tmax) / 2" in out
        assert "frost_index" not in out  # wine grape does not score it


class TestRunPredict:
    def _args(self, crop="coffee", region="ethiopia", gcm=None):
        argv = ["run", "--crop", crop, "--region", region, "--phase", "predict"]
        if gcm:
            argv += ["--gcm", *gcm]
        return build_arg_parser().parse_args(argv)

    def test_unknown_region_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Unknown region"):
            run_predict(self._args(region="nowhere_land"))

    def test_missing_profile_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Crop profile not found"):
            run_predict(self._args(crop="no_such_crop_xyz"))

    def test_missing_cmip6_data_raises_system_exit_naming_the_ingest_script(self):
        with patch(
            "groundshift.cli.PredictPhaseRunner.run",
            side_effect=FileNotFoundError(
                "wc2.1_10m_bioc_MIROC6_ssp245_2021-2040.tif\n"
                "Run: python scripts/ingest/download_worldclim_future.py"
            ),
        ):
            with pytest.raises(SystemExit, match="download_worldclim_future.py"):
                run_predict(self._args())

    def test_missing_data_names_only_the_script_that_downloads_it(self):
        # Predict also reads WorldClim's normals (elevation, wind, radiation), and
        # each error already says which download is missing.
        missing = "WorldClim file not found: elev.tif\nRun: python download_worldclim.py"
        with patch(
            "groundshift.cli.PredictPhaseRunner.run", side_effect=FileNotFoundError(missing)
        ):
            with pytest.raises(SystemExit) as stopped:
                run_predict(self._args())
        assert str(stopped.value) == f"Required data not found: {missing}"

    def test_predict_reads_worldclim_cmip6_for_the_chosen_models(self):
        with patch("groundshift.cli.WorldClimFutureSource") as source_cls:
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                run_predict(self._args(gcm=["MRI-ESM2-0", "MIROC6"]))
        assert source_cls.call_args.kwargs["gcms"] == ["MRI-ESM2-0", "MIROC6"]

    def test_predict_output_names_the_climate_data_and_every_model(self, capsys):
        # Provenance: the models that drove a projection travel with it, so a
        # result from a hand-picked model cannot pass as the default.
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(self._args(gcm=["MRI-ESM2-0", "MIROC6"]))
        out = capsys.readouterr().out
        assert "WorldClim 2.1 CMIP6" in out
        assert "mean of 2 models: MRI-ESM2-0, MIROC6" in out

    def test_a_single_chosen_model_is_named_as_a_single_model(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(self._args(gcm=["UKESM1-0-LL"]))
        out = capsys.readouterr().out
        assert "1 model: UKESM1-0-LL" in out
        assert "mean of" not in out

    def test_predict_labels_show_the_20_year_period(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(self._args())
        out = capsys.readouterr().out
        assert "[ssp245 / 2021-2040]" in out
        assert "[ssp585 / 2081-2100]" in out

    def test_happy_path_prints_predict_header(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(self._args())
        out = capsys.readouterr().out
        assert "Predict phase" in out
        assert "coffee" in out
        assert "ethiopia" in out

    def test_happy_path_prints_one_line_per_projection(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(self._args())
        out = capsys.readouterr().out
        assert "ssp245" in out
        assert "ssp585" in out
        assert "2040" in out
        assert "2100" in out


# ---------------------------------------------------------------------------
# run_prescribe execution tests
# ---------------------------------------------------------------------------


class TestRunPrescribe:
    def _args(self, crop="coffee", region="ethiopia"):
        return build_arg_parser().parse_args(
            ["run", "--crop", crop, "--region", region, "--phase", "prescribe"]
        )

    def test_unknown_region_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Unknown region"):
            run_prescribe(self._args(region="nowhere_land"))

    def test_missing_profile_raises_system_exit(self):
        with pytest.raises(SystemExit, match="Crop profile not found"):
            run_prescribe(self._args(crop="no_such_crop_xyz"))

    def test_missing_data_raises_system_exit(self):
        with patch(
            "groundshift.cli.DescribePhaseRunner.run",
            side_effect=FileNotFoundError("worldclim_mean_annual_temp_c.tif"),
        ):
            with pytest.raises(SystemExit, match="Required data not found"):
                run_prescribe(self._args())

    def test_prescribe_reads_worldclim_cmip6_for_the_chosen_models(self):
        with patch("groundshift.cli.WorldClimFutureSource") as source_cls:
            with patch(
                "groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()
            ):
                with patch(
                    "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
                ):
                    with patch(
                        "groundshift.cli.PrescribePhaseRunner.run",
                        return_value=_fake_prescribe_result(),
                    ):
                        run_prescribe(
                            build_arg_parser().parse_args(
                                ["run", "--crop", "coffee", "--region", "ethiopia"]
                                + ["--phase", "prescribe", "--gcm", "MIROC6"]
                            )
                        )
        assert source_cls.call_args.kwargs["gcms"] == ["MIROC6"]

    def test_prescribe_output_names_the_climate_data_and_models(self, capsys):
        from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS

        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    run_prescribe(self._args())
        out = capsys.readouterr().out
        assert "WorldClim 2.1 CMIP6" in out
        assert f"mean of 5 models: {', '.join(DEFAULT_GCMS)}" in out
        assert "[ssp245 / 2021-2040]" in out

    def test_happy_path_prints_prescribe_header(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    run_prescribe(self._args())
        out = capsys.readouterr().out
        assert "Prescribe phase" in out
        assert "coffee" in out
        assert "ethiopia" in out

    def test_happy_path_prints_one_line_per_change_projection(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    run_prescribe(self._args())
        out = capsys.readouterr().out
        assert "ssp245" in out
        assert "ssp585" in out
        assert "gaining" in out
        assert "losing" in out
        assert "mean_delta" in out

    def test_opportunity_zones_header_printed(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    with patch(
                        "groundshift.cli.GainZoneDetector.detect",
                        return_value=_fake_opportunity_zone_result(),
                    ):
                        run_prescribe(self._args())
        assert "opportunity" in capsys.readouterr().out.lower()

    def test_opportunity_zones_cell_count_printed(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    with patch(
                        "groundshift.cli.GainZoneDetector.detect",
                        return_value=_fake_opportunity_zone_result(),
                    ):
                        run_prescribe(self._args())
        out = capsys.readouterr().out
        assert "cells" in out

    def test_loss_zones_header_printed(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    with patch(
                        "groundshift.cli.LossZoneDetector.detect",
                        return_value=_fake_loss_zone_result(),
                    ):
                        run_prescribe(self._args())
        assert "loss" in capsys.readouterr().out.lower()

    def test_loss_zones_cell_count_printed(self, capsys):
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()):
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    with patch(
                        "groundshift.cli.LossZoneDetector.detect",
                        return_value=_fake_loss_zone_result(),
                    ):
                        run_prescribe(self._args())
        out = capsys.readouterr().out
        assert "cells" in out


def _uniform(value: float) -> PredictResult:
    # The same score in every cell, under both of the fakes' projections.
    score = xr.DataArray(np.full((2, 2), value))
    suitability = SuitabilityResult(score=score, confidence=score)
    return PredictResult(
        projections=[
            PredictProjection("ssp245", 2040, suitability),
            PredictProjection("ssp585", 2100, suitability),
        ]
    )


class TestAlternatives:
    """Prescribe scores the other crops on the run's projections and ranks them by
    their mean score where the crop is losing (core/opportunity/alternatives.py).

    With the fakes, coffee's loss zones are one cell each: under ssp245 / 2040 the
    cell coffee scores 0.8, under ssp585 / 2100 the cell it scores 0.3."""

    _OTHERS = {"cacao", "maize", "olive", "tea", "wheat", "wine_grape"}

    def _run(self, capsys, scores=None, prescribe=None, **arg_changes):
        def predict(profile, region, time_range):
            crop = profile["crop_id"]
            if crop == args.crop:
                return _fake_predict_result()
            value = (scores or {}).get(crop, 0.2)
            if isinstance(value, Exception):
                raise value
            return value if isinstance(value, PredictResult) else _uniform(value)

        args = TestRunPrescribe()._args()
        for name, value in arg_changes.items():
            setattr(args, name, value)
        with (
            patch("groundshift.cli.WorldClimFutureSource"),
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()),
            patch("groundshift.cli.PredictPhaseRunner.run", side_effect=predict) as run,
            patch(
                "groundshift.cli.PrescribePhaseRunner.run",
                return_value=prescribe or _fake_prescribe_result(),
            ),
        ):
            run_prescribe(args)
        return capsys.readouterr().out, [c.args[0] for c in run.call_args_list]

    def test_every_other_crop_is_scored_for_each_loss_zone(self, capsys):
        # Coffee once, on every projection; each other crop once per zone.
        _, profiles = self._run(capsys)
        assert profiles[0]["crop_id"] == "coffee"
        counts = Counter(p["crop_id"] for p in profiles[1:])
        assert counts == dict.fromkeys(self._OTHERS, 2)

    def test_other_crops_are_scored_on_each_zones_cells_alone(self, capsys):
        from groundshift.core.envelope.cells_only import CellsOnlySource

        kept = []

        def spy(source, cells):
            kept.append(cells.values.copy())
            return CellsOnlySource(source, cells)

        with patch("groundshift.cli.CellsOnlySource", side_effect=spy):
            self._run(capsys)
        # Zone by zone, so each projection's climate is read once for every crop.
        ssp245, ssp585 = [[False, True], [False, False]], [[False, False], [True, False]]
        assert [k.tolist() for k in kept] == [ssp245, ssp585]

    def test_each_crop_gets_its_mean_in_each_loss_zone_best_first(self, capsys):
        out, _ = self._run(capsys, scores={"tea": 0.9, "maize": 0.7})
        assert "  alternatives where Coffee (Arabica) is losing" in out
        assert "loss zone cells" in out
        tea = next(line for line in out.splitlines() if " 1. Tea " in line)
        assert tea.split()[2:4] == ["0.90", "0.90"] and tea.endswith("climate limits")
        maize = next(line for line in out.splitlines() if " 2. Maize " in line)
        assert maize.split()[2:4] == ["0.70", "0.70"] and maize.endswith("GAEZ v4 crop cycles")
        own = next(line for line in out.splitlines() if "Coffee (Arabica) itself" in line)
        assert own.split()[3:5] == ["0.80", "0.30"]

    def test_the_columns_are_the_scenarios_and_periods(self, capsys):
        out, _ = self._run(capsys)
        lines = out.splitlines()
        head = next(i for i, line in enumerate(lines) if "alternatives where" in line)
        assert lines[head + 1].split() == ["ssp245", "ssp585"]
        assert lines[head + 2].split() == ["2021-2040", "2081-2100"]
        assert lines[head + 3].split() == ["loss", "zone", "cells", "1", "1"]

    def test_the_ranking_says_how_it_is_made_and_that_methods_differ_in_scale(self, capsys):
        out, _ = self._run(capsys)
        assert "ranked by the average of the columns" in out
        assert "not the same scale" in out

    def test_two_methods_are_enough_to_warn_about_scale(self, capsys):
        # Without maize and wheat, coffee itself and cacao are GAEZ perennials and the
        # rest are scored on climate limits.
        missing = FileNotFoundError("no data")
        out, _ = self._run(capsys, scores=dict.fromkeys(["maize", "wheat"], missing))
        assert "scored different ways (GAEZ v4 perennial, climate limits)" in out

    def test_crops_all_scored_one_way_carry_no_scale_warning(self, capsys):
        # Coffee itself and cacao, both GAEZ perennials, are all that is left.
        missing = FileNotFoundError("no data")
        others = ["maize", "olive", "tea", "wheat", "wine_grape"]
        out, _ = self._run(capsys, scores=dict.fromkeys(others, missing))
        assert "not the same scale" not in out

    def test_a_crop_without_its_data_is_named_and_the_rest_are_ranked(self, capsys):
        missing = ValueError("GAEZ v4's agro-climatic constraint tables are not in data/gaez")
        out, _ = self._run(capsys, scores={"cacao": missing, "tea": 0.9})
        assert (
            "    not scored: Cacao: GAEZ v4's agro-climatic constraint tables are not in data/gaez"
        ) in out
        assert " 1. Tea " in out
        assert " Cacao " not in out.split("alternatives where")[1].split("    not scored:")[0]

    def test_a_missing_file_is_named_the_same_way(self, capsys):
        missing = FileNotFoundError("WorldClim file not found: x.tif\nRun: python get.py")
        out, _ = self._run(capsys, scores={"olive": missing})
        assert "    not scored: Olive: WorldClim file not found: x.tif Run: python get.py" in out

    def test_without_a_loss_zone_no_other_crop_is_scored(self, capsys):
        gaining = xr.DataArray(np.full((2, 2), 0.2))
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, gaining),
                ChangeProjection("ssp585", 2100, gaining),
            ]
        )
        out, profiles = self._run(capsys, prescribe=prescribe)
        assert [p["crop_id"] for p in profiles] == ["coffee"]
        assert "  alternatives: no loss zone in any projection, so none to rank" in out

    def test_a_crop_scored_on_part_of_a_zone_is_flagged(self, capsys):
        # Every cell falls by 0.5, so each zone is the four cells coffee scores 0.3 or more.
        falling = xr.DataArray(np.full((2, 2), -0.5))
        prescribe = PrescribeResult(
            change_projections=[
                ChangeProjection("ssp245", 2040, falling),
                ChangeProjection("ssp585", 2100, falling),
            ]
        )
        score = xr.DataArray(np.array([[np.nan, 0.8], [0.4, 0.6]]))
        part = SuitabilityResult(score=score, confidence=score)
        tea = PredictResult(
            projections=[
                PredictProjection("ssp245", 2040, part),
                PredictProjection("ssp585", 2100, part),
            ]
        )
        out, _ = self._run(capsys, scores={"tea": tea}, prescribe=prescribe)
        row = next(line for line in out.splitlines() if ". Tea " in line)
        assert row.split()[2:4] == ["0.60*", "0.60*"]
        assert "* the crop has no score for some of the zone's cells" in out

    def test_with_rainfall_annual_crops_are_compared_on_rainfall_limits(self, capsys):
        # Wheat, scored on GAEZ seasons, has a water balance to drop.
        _, profiles = self._run(capsys, crop="wheat", rainfall="annual")
        assert profiles[0]["crop_id"] == "wheat"
        assert all("water_balance" not in p["climate_envelope"] for p in profiles)

    def test_the_crop_and_the_others_are_scored_under_the_chosen_regime(self, capsys):
        out, profiles = self._run(capsys, crop="wheat", water="irrigated")
        assert profiles[0]["crop_id"] == "wheat"
        assert all(
            "annual_precipitation_mm" not in p["climate_envelope"].get("thresholds", {})
            for p in profiles
        )
        assert "  water:   irrigated" in out


class TestOutputsNameTheirPlugins:
    """Every output names its data, plugins included: a run says which plugins
    changed its scores and what data they used, or that none did."""

    @staticmethod
    def _with_plugins(*lines):
        suitability = _fake_suitability()
        return SuitabilityResult(
            score=suitability.score, confidence=suitability.confidence, plugins=tuple(lines)
        )

    def test_describe_says_when_no_plugin_changed_the_score(self, capsys):
        result = DescribeResult(suitability=self._with_plugins())
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(TestRunDescribe()._args())
        assert "  plugins: none\n" in capsys.readouterr().out

    def test_describe_names_each_plugin_and_its_data(self, capsys):
        result = DescribeResult(
            suitability=self._with_plugins("Frost: ERA5 daily minimum, 1981-2000")
        )
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            with patch("groundshift.cli.load_anchors_from_profile", return_value=[]):
                run_describe(TestRunDescribe()._args())
        assert "  plugins:\n    - Frost: ERA5 daily minimum, 1981-2000\n" in capsys.readouterr().out

    def test_predict_names_the_plugins_of_its_projections_once(self, capsys):
        lines = ("Frost: projected daily minimum",)
        result = PredictResult(
            projections=[
                PredictProjection("ssp245", 2040, self._with_plugins(*lines)),
                PredictProjection("ssp585", 2100, self._with_plugins(*lines)),
            ]
        )
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=result):
            run_predict(TestRunPredict()._args())
        out = capsys.readouterr().out
        assert out.count("Frost: projected daily minimum") == 1

    def test_prescribe_names_the_plugins_behind_today_and_the_projections(self, capsys):
        # Prescribe compares describe and predict scores: their plugins are its plugins.
        describe = DescribeResult(suitability=self._with_plugins("Frost: observed"))
        predict = PredictResult(
            projections=[
                PredictProjection("ssp245", 2040, self._with_plugins("Frost: projected")),
                PredictProjection("ssp585", 2100, self._with_plugins("Frost: projected")),
            ]
        )
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=describe):
            with patch("groundshift.cli.PredictPhaseRunner.run", return_value=predict):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    run_prescribe(TestRunPrescribe()._args())
        out = capsys.readouterr().out
        assert "  plugins:\n    - Frost: observed\n    - Frost: projected\n" in out

    def test_predict_says_when_no_plugin_changed_a_projection(self, capsys):
        with patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()):
            run_predict(TestRunPredict()._args())
        assert "  plugins: none\n" in capsys.readouterr().out


class TestPrescribeContext:
    """Land tenure is shown beside prescribe's recommendations, cited, never scored."""

    @staticmethod
    def _run(capsys, context_dir, region="ethiopia"):
        with patch("groundshift.cli._CONTEXT_DIR", context_dir):
            with patch(
                "groundshift.cli.DescribePhaseRunner.run", return_value=_fake_describe_result()
            ):
                with patch(
                    "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
                ):
                    with patch(
                        "groundshift.cli.PrescribePhaseRunner.run",
                        return_value=_fake_prescribe_result(),
                    ):
                        run_prescribe(
                            build_arg_parser().parse_args(
                                ["run", "--crop", "coffee", "--region", region]
                                + ["--phase", "prescribe"]
                            )
                        )
        return capsys.readouterr().out

    def test_the_region_countries_land_tenure_follows_the_suggestions(self, capsys, tmp_path):
        import json

        (tmp_path / "prindex_2024_national.json").write_text(
            json.dumps(
                {
                    "source": "Prindex round two (2023-2024)",
                    "license": "CC BY-NC 4.0",
                    "countries": {"ETH": {"insecure": 0.208, "adults": 914}},
                }
            ),
            encoding="utf-8",
        )
        out = self._run(capsys, tmp_path)
        context = out.index("  context (not scored):\n    land tenure: adults who think it likely")
        assert "(Prindex round two (2023-2024), CC BY-NC 4.0; national, not farmland only)\n" in out
        assert "\n      Ethiopia: 21% (914 adults surveyed)\n" in out
        assert context > out.index("alternatives where")

    def test_without_the_data_it_says_how_to_get_it(self, capsys, tmp_path):
        out = self._run(capsys, tmp_path)
        assert (
            "  context (not scored):\n"
            "    land tenure: no data (run python scripts/ingest/download_land_tenure.py)\n"
        ) in out


class TestAnchorCells:
    """Anchors are judged where the crop is grown when the crop map is on disk."""

    @staticmethod
    def _write(path, value):
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=12,
            width=12,
            count=1,
            dtype="float32",
            crs=CRS.from_epsg(4326),
            transform=from_bounds(72.0, 27.0, 78.0, 33.0, 12, 12),
        ) as dst:
            dst.write(np.full((1, 12, 12), value, dtype="float32"))

    @staticmethod
    def _describe(capsys, crop_map_dir, crop="wheat"):
        grid = xr.DataArray(
            np.full((3, 3), 0.5),
            dims=("y", "x"),
            coords={"y": [32.0, 30.0, 28.0], "x": [73.0, 75.0, 77.0]},
        )
        result = DescribeResult(suitability=SuitabilityResult(score=grid, confidence=grid))
        argv = ["run", "--crop", crop, "--region", "ethiopia", "--phase", "describe"]
        argv += ["--water", "irrigated"]
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=result),
            patch("groundshift.cli._MONFREDA_DIR", crop_map_dir),
        ):
            run_describe(build_arg_parser().parse_args(argv))
        return capsys.readouterr().out

    def test_with_the_crop_map_each_anchor_says_which_cells_it_stands_on(self, capsys, tmp_path):
        self._write(tmp_path / "wheat_HarvestedAreaHectares.tif", 1000.0)
        self._write(tmp_path / "wheat_DataQuality_HarvestedArea.tif", 1.0)
        out = self._describe(capsys, tmp_path)
        assert "    cells: where the crop is grown, from Monfreda et al. (2008)" in out
        assert "Punjab — Pakistan / Northwest India: 0.500" in out
        assert "      weighted by " in out and "thousand ha of wheat (census mostly county)" in out

    def test_without_the_crop_map_anchors_are_judged_on_the_whole_box_and_it_says_how_to_fix(
        self, capsys, tmp_path
    ):
        out = self._describe(capsys, tmp_path)
        assert (
            "    cells: whole box (crop map not downloaded: "
            "python scripts/ingest/download_monfreda.py)"
        ) in out
        assert "Punjab — Pakistan / Northwest India: 0.500" in out


class TestAnchorElevationBands:
    """An anchor with a published elevation band is judged on cells within it,
    using WorldClim's elevation on the score grid."""

    @staticmethod
    def _write_elevation(directory):
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import from_bounds

        # Rows at 7.0, 6.5 and 6.0°N: 2500 m, 1500 m and 500 m.
        values = np.repeat([[2500.0], [1500.0], [500.0]], 3, axis=1).astype("float32")
        with rasterio.open(
            directory / "wc2.1_10m_elev.tif",
            "w",
            driver="GTiff",
            height=3,
            width=3,
            count=1,
            dtype="float32",
            crs=CRS.from_epsg(4326),
            transform=from_bounds(37.75, 5.75, 39.25, 7.25, 3, 3),
        ) as dst:
            dst.write(values[np.newaxis])

    @staticmethod
    def _describe(capsys, worldclim_dir, monfreda_dir):
        grid = xr.DataArray(
            np.repeat([[0.1], [0.6], [0.9]], 3, axis=1),
            dims=("y", "x"),
            coords={"y": [7.0, 6.5, 6.0], "x": [38.0, 38.5, 39.0]},
        )
        result = DescribeResult(suitability=SuitabilityResult(score=grid, confidence=grid))
        argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "describe"]
        with (
            patch("groundshift.cli.DescribePhaseRunner.run", return_value=result),
            patch("groundshift.cli._WORLDCLIM_DIR", worldclim_dir),
            patch("groundshift.cli._MONFREDA_DIR", monfreda_dir),
        ):
            run_describe(build_arg_parser().parse_args(argv))
        return capsys.readouterr().out

    def test_sidama_is_judged_at_coffee_elevations_only(self, capsys, tmp_path):
        self._write_elevation(tmp_path)
        out = self._describe(capsys, tmp_path, tmp_path)
        assert "Yirgacheffe / Sidama: 0.600  (expected >= 0.70)  *** ALERT ***" in out
        assert "      cells at 991-2263 m only (3 cells)" in out

    def test_without_elevation_data_it_says_how_to_get_it(self, capsys, tmp_path):
        with pytest.raises(SystemExit, match="download_worldclim.py"):
            self._describe(capsys, tmp_path, tmp_path)


class TestConsoleEncoding:
    """Output redirected to a file or pipe on Windows is written in the console's
    code page (cp1252), which lacks characters in place names such as
    Karacadağ. A real run crashed with UnicodeEncodeError at the anchor list."""

    def test_a_name_the_console_cannot_show_is_replaced_not_a_crash(self, monkeypatch, tmp_path):
        import io
        import sys

        from groundshift.cli import main

        grid = xr.DataArray(
            np.full((3, 3), 0.5),
            dims=("y", "x"),
            coords={"y": [38.4, 37.8, 37.2], "x": [38.2, 39.2, 40.2]},
        )
        result = DescribeResult(suitability=SuitabilityResult(score=grid, confidence=grid))
        monkeypatch.setattr("groundshift.cli._MONFREDA_DIR", tmp_path)  # no crop map

        raw = io.BytesIO()
        console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stdout", console)
        argv = [
            "groundshift",
            "run",
            "--crop",
            "wheat",
            "--region",
            "ethiopia",
            "--phase",
            "describe",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        with patch("groundshift.cli.DescribePhaseRunner.run", return_value=result):
            main()
        console.flush()
        out = raw.getvalue().decode("cp1252")
        assert "Karacada? — Southern Anatolia" in out
        assert "days below 5 °C" in out  # what the code page has is kept


class TestModuleEntryPoints:
    """USAGE.md runs Groundshift as `python -m groundshift` and
    `python -m groundshift.cli`, for machines where the `groundshift` command
    is not on the PATH. Both once did nothing: one failed, one exited silently."""

    @pytest.mark.parametrize("module", ["groundshift", "groundshift.cli"])
    def test_python_dash_m_runs_the_cli(self, module):
        import subprocess
        import sys

        done = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert "usage:" in done.stdout and "run" in done.stdout


class TestOptionsAPhaseDoesNotRead:
    """A phase refused nothing it does not read: predict --gaez ran and printed no
    comparison, prescribe --source era5 measured change from WorldClim anyway."""

    @pytest.mark.parametrize(
        "phase, extra, match",
        [
            ("describe", ["--gcm", "MIROC6"], "--gcm"),
            ("predict", ["--source", "era5"], "--source"),
            ("predict", ["--baseline", "2001-2020"], "--baseline"),
            ("predict", ["--imagery", "landsat"], "--imagery"),
            ("predict", ["--gaez"], "--gaez"),
            ("prescribe", ["--source", "era5"], "ERA5"),
            ("prescribe", ["--gaez"], "--gaez"),
        ],
    )
    def test_an_option_the_phase_does_not_read_is_refused(self, phase, extra, match):
        runners = {"describe": run_describe, "predict": run_predict, "prescribe": run_prescribe}
        argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", phase, *extra]
        with patch("groundshift.cli.DescribePhaseRunner") as describe:
            with patch("groundshift.cli.PredictPhaseRunner") as predict:
                with pytest.raises(SystemExit, match=match):
                    runners[phase](build_arg_parser().parse_args(argv))
        assert not describe.called and not predict.called  # refused before any work

    def test_predict_and_prescribe_still_use_the_default_models(self):
        from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS

        argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "predict"]
        with patch("groundshift.cli.WorldClimFutureSource") as source_cls:
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                run_predict(build_arg_parser().parse_args(argv))
        assert source_cls.call_args.kwargs["gcms"] == DEFAULT_GCMS


class TestPrescribeImagery:
    """Prescribe scored the baseline without imagery, so every zone's confidence
    counted the CMIP6 signal alone, whatever --imagery asked for."""

    def _run(self, *extra):
        argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "prescribe"]
        with patch("groundshift.cli.DescribePhaseRunner") as describe:
            describe.return_value.run.return_value = _fake_describe_result()
            with patch(
                "groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()
            ):
                with patch(
                    "groundshift.cli.PrescribePhaseRunner.run",
                    return_value=_fake_prescribe_result(),
                ):
                    run_prescribe(build_arg_parser().parse_args([*argv, *extra]))
        return describe.call_args.kwargs

    def test_the_baseline_is_scored_with_the_imagery_asked_for(self, capsys):
        from groundshift.core.imagery.landsat_source import LandsatSource
        from groundshift.core.imagery.sentinel2_source import Sentinel2Source

        kwargs = self._run("--imagery", "sentinel2", "landsat")
        assert isinstance(kwargs["imagery_source"], Sentinel2Source)
        assert isinstance(kwargs["landsat_source"], LandsatSource)
        out = capsys.readouterr().out
        assert "sentinel2_ndvi_ethiopia.tif" in out and "landsat_ndvi_trend_ethiopia.tif" in out

    def test_without_imagery_the_baseline_has_none(self, capsys):
        kwargs = self._run()
        assert kwargs.get("imagery_source") is None and kwargs.get("landsat_source") is None
        assert "imagery:" not in capsys.readouterr().out

    def test_the_report_says_what_the_confidence_counts(self, capsys):
        # Only the Landsat trend in each zone's cells; the Sentinel-2 divergence is
        # not counted (core/opportunity/zone_confidence.py), which a run given
        # --imagery sentinel2 alone must say rather than leave the user to guess.
        self._run("--imagery", "sentinel2")
        imagery = next(line for line in capsys.readouterr().out.splitlines() if "imagery:" in line)
        assert "Landsat trend in each zone's cells" in imagery
        assert "Sentinel-2" in imagery and "not counted" in imagery


class TestTrendRule:
    """Which rule judges a zone's own Landsat trend (core/opportunity/trend_rules.py)
    is the user's choice; prescribe says which it used and what each zone showed."""

    def _run(self, *extra, describe_result=None):
        from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
        from groundshift.core.opportunity.loss_zone_detector import LossZoneDetector

        argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", "prescribe"]
        with (
            patch("groundshift.cli.DescribePhaseRunner") as describe,
            patch("groundshift.cli.PredictPhaseRunner.run", return_value=_fake_predict_result()),
            patch(
                "groundshift.cli.PrescribePhaseRunner.run", return_value=_fake_prescribe_result()
            ),
            patch("groundshift.cli.GainZoneDetector", wraps=GainZoneDetector) as gain,
            patch("groundshift.cli.LossZoneDetector", wraps=LossZoneDetector) as loss,
        ):
            describe.return_value.run.return_value = describe_result or _fake_describe_result()
            run_prescribe(build_arg_parser().parse_args([*argv, *extra]))
        return gain.call_args.kwargs, loss.call_args.kwargs

    def _with_trend(self, yearly=None):
        from groundshift.models.trend_result import TrendResult

        result = _fake_describe_result()
        result.trend = TrendResult(
            slope=xr.DataArray(np.array([[0.003, 0.003], [0.003, 0.003]])), yearly=yearly
        )
        return result

    @staticmethod
    def _yearly():
        return xr.DataArray(
            np.full((2, 3, 2, 2), 0.4),
            dims=("correction", "year", "dim_0", "dim_1"),
            coords={"correction": ["region", "roy2016"], "year": [2000, 2001, 2002]},
            attrs={"harmonize": "region"},
        )

    def test_the_rule_and_level_asked_for_judge_every_zone(self, capsys):
        options = ("--imagery", "landsat", "--trend-rule", "both", "--trend-alpha", "0.01")
        gain, loss = self._run(*options, describe_result=self._with_trend(self._yearly()))
        assert gain == loss == {"trend_rule": "both", "alpha": 0.01}
        imagery = next(line for line in capsys.readouterr().out.splitlines() if "imagery:" in line)
        assert "by the both rule" in imagery and "alpha 0.01" in imagery

    def test_by_default_the_significance_rule_judges(self, capsys):
        trend = self._with_trend(self._yearly())
        gain, _ = self._run("--imagery", "landsat", describe_result=trend)
        assert gain == {"trend_rule": "significance", "alpha": 0.05}
        assert "by the significance rule, alpha 0.05" in capsys.readouterr().out

    def test_a_level_alone_sets_the_default_rules_test(self):
        options = ("--imagery", "landsat", "--trend-alpha", "0.01")
        gain, _ = self._run(*options, describe_result=self._with_trend(self._yearly()))
        assert gain == {"trend_rule": "significance", "alpha": 0.01}

    def test_the_default_without_each_years_ndvi_says_how_to_fix_it(self):
        # A Landsat download from before December 26, 2026 kept the trend alone.
        with pytest.raises(SystemExit) as refused:
            self._run("--imagery", "landsat", describe_result=self._with_trend())
        message = str(refused.value)
        assert message.startswith("--trend-rule significance (the default): ")
        assert "download_landsat.py" in message and "--trend-rule sign" in message

    def test_each_zone_says_what_its_cells_showed(self, capsys):
        self._run("--imagery", "landsat", describe_result=self._with_trend(self._yearly()))
        zones = [line for line in capsys.readouterr().out.splitlines() if "confidence=" in line]
        with_cells = [line for line in zones if " 0 cells" not in line]
        assert with_cells and all("trend +0.0030 NDVI/yr" in line for line in with_cells)
        assert all("no trend in its cells" in line for line in zones if " 0 cells" in line)

    def test_a_rule_without_a_landsat_trend_is_refused(self):
        with pytest.raises(SystemExit, match="--imagery landsat"):
            self._run("--trend-rule", "size")

    def test_a_level_for_a_rule_without_a_test_is_refused(self):
        with pytest.raises(SystemExit, match="significance"):
            self._run("--imagery", "landsat", "--trend-rule", "size", "--trend-alpha", "0.1")

    def test_a_level_outside_zero_to_one_is_refused(self):
        with pytest.raises(SystemExit, match="between 0 and 1"):
            self._run("--imagery", "landsat", "--trend-rule", "significance", "--trend-alpha", "5")

    def test_a_rule_the_download_cannot_serve_says_how_to_fix_it(self):
        with pytest.raises(SystemExit, match="download_landsat.py"):
            self._run(
                "--imagery", "landsat", "--trend-rule", "significance",
                describe_result=self._with_trend(),
            )  # fmt: skip

    def test_other_phases_refuse_it(self):
        from groundshift.cli import _refuse_options_not_read

        for phase in ("describe", "predict"):
            argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", phase]
            args = build_arg_parser().parse_args([*argv, "--trend-rule", "size"])
            with pytest.raises(SystemExit, match="prescribe"):
                _refuse_options_not_read(args)


class TestRainTakenOut:
    """--restrend: prescribe judges each zone on RESTREND's residuals, the Landsat
    NDVI less what each year's rain explains (core/imagery/restrend.py)."""

    def _run(self, *extra, describe_result=None, rain=None):
        from groundshift.models.trend_result import TrendResult

        seen = {}

        def fake_without_rain(trend, monthly, choice, alpha):
            seen.update(trend=trend, monthly=monthly, choice=choice, alpha=alpha)
            return TrendResult(slope=trend.slope * 0 - 0.001, yearly=trend.yearly)

        def fake_rain(region):
            if rain is None:
                raise FileNotFoundError(
                    "CHIRPS file not found: run python scripts/ingest/download_chirps.py"
                )
            seen["region"] = region
            return rain

        with (
            patch("groundshift.cli.trend_without_rain", side_effect=fake_without_rain),
            patch("groundshift.cli.monthly_rain", side_effect=fake_rain),
        ):
            TestTrendRule()._run(*extra, describe_result=describe_result)
        return seen

    def _trend(self):
        rule = TestTrendRule()
        return rule._with_trend(rule._yearly())

    def test_the_zones_are_judged_on_the_residuals(self, capsys):
        seen = self._run("--imagery", "landsat", "--restrend", describe_result=self._trend(),
                         rain="the rain")  # fmt: skip
        assert seen["region"] == "ethiopia" and seen["monthly"] == "the rain"
        assert (seen["choice"].window, seen["choice"].fit, seen["alpha"]) == (
            "year",
            "linear",
            0.05,
        )
        out = capsys.readouterr().out
        imagery = next(line for line in out.splitlines() if "imagery:" in line)
        assert "RESTREND's residuals (calendar-year rain, linear fit; CHIRPS v3" in imagery
        zones = [
            line for line in out.splitlines() if "confidence=" in line and " 0 cells" not in line
        ]
        assert zones and all("trend -0.0010 NDVI/yr" in line for line in zones)

    def test_its_choices_and_the_trend_level_are_passed(self):
        seen = self._run(
            "--imagery", "landsat", "--restrend", "--rain-window", "best", "--rain-fit", "log",
            "--trend-alpha", "0.01", describe_result=self._trend(), rain="the rain",
        )  # fmt: skip
        assert (seen["choice"].window, seen["choice"].fit, seen["alpha"]) == ("best", "log", 0.01)

    def test_without_it_the_trend_is_the_ndvis(self, capsys):
        seen = self._run("--imagery", "landsat", describe_result=self._trend(), rain="the rain")
        assert seen == {}
        assert "RESTREND" not in capsys.readouterr().out

    def test_no_rain_file_says_what_to_run(self):
        with pytest.raises(SystemExit, match="Required data not found: CHIRPS.*download_chirps"):
            self._run("--imagery", "landsat", "--restrend", describe_result=self._trend())

    def test_a_trend_it_cannot_serve_says_why(self):
        def refuse(trend, monthly, choice, alpha):
            raise ValueError("taking the rain out reads each year's NDVI")

        with (
            patch("groundshift.cli.trend_without_rain", side_effect=refuse),
            patch("groundshift.cli.monthly_rain", return_value="the rain"),
            pytest.raises(SystemExit, match="--restrend: taking the rain out"),
        ):
            TestTrendRule()._run(
                "--imagery", "landsat", "--restrend", describe_result=self._trend()
            )

    def test_without_landsat_it_is_refused(self):
        with pytest.raises(SystemExit, match="--restrend.*--imagery landsat"):
            self._run("--restrend")

    def test_other_phases_refuse_it(self):
        from groundshift.cli import _refuse_options_not_read

        for phase in ("describe", "predict"):
            argv = ["run", "--crop", "coffee", "--region", "ethiopia", "--phase", phase]
            args = build_arg_parser().parse_args([*argv, "--imagery", "landsat", "--restrend"])
            with pytest.raises(SystemExit, match="--restrend.*prescribe"):
                _refuse_options_not_read(args)

    def test_rain_options_without_it_are_refused(self):
        for option in (["--rain-window", "best"], ["--rain-fit", "log"]):
            with pytest.raises(SystemExit, match="add --restrend"):
                self._run("--imagery", "landsat", *option, describe_result=self._trend())


class TestZoneEvidence:
    def test_it_shows_the_trend_floor_and_test_it_has(self):
        from groundshift.cli import _zone_evidence
        from groundshift.core.imagery.mann_kendall import TrendTest
        from groundshift.models.zone_trend import ZoneTrend

        test = TrendTest(s=-40, variance=1.0, factor=1.0, z=-1.2, p=0.234, slope=-0.0004, years=39)
        assert _zone_evidence(ZoneTrend(-0.00052, 0.00041, test)) == (
            "  trend -0.0005 NDVI/yr, floor 0.0004, p=0.23"
        )
        assert _zone_evidence(ZoneTrend(0.0003, None, None)) == "  trend +0.0003 NDVI/yr"

    def test_without_a_trend_it_shows_nothing(self):
        from groundshift.cli import _zone_evidence
        from groundshift.models.zone_trend import ZoneTrend

        assert _zone_evidence(None) == ""
        assert _zone_evidence(ZoneTrend(None, None, None)) == "  no trend in its cells"
