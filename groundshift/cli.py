import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from groundshift.core.calibration.anchor_loader import load_anchors_from_profile
from groundshift.core.calibration.anchor_scorer import score_anchors
from groundshift.core.calibration.crop_area import (
    CropArea,
    CropAreaDataNotFoundError,
    MonfredaSource,
)
from groundshift.core.context.land_tenure import INGEST_COMMAND, LandTenureContext
from groundshift.core.envelope.calculators import load_calculators
from groundshift.core.envelope.caveats import profile_caveats
from groundshift.core.envelope.climate_envelope import scored_variables
from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.era5_source import ERA5Source
from groundshift.core.envelope.manifest_provider import ManifestError, ManifestProvider
from groundshift.core.envelope.monthly import MonthlyClimateProvider
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import WATER_REGIMES, for_water_regime
from groundshift.core.envelope.winter import WinterSeason
from groundshift.core.envelope.worldclim_future_source import (
    DEFAULT_GCMS,
    WorldClimFutureSource,
    period_label,
)
from groundshift.core.envelope.worldclim_monthly_provider import (
    WorldClimHistoricalProvider,
    WorldClimNormalsProvider,
    parse_period,
)
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.core.imagery.landsat_source import LandsatSource
from groundshift.core.imagery.sentinel2_source import Sentinel2Source
from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
from groundshift.core.opportunity.loss_zone_detector import LossZoneDetector
from groundshift.core.opportunity.transition_recommender import TransitionRecommender
from groundshift.core.phases.describe import DescribePhaseRunner
from groundshift.core.phases.predict import PredictPhaseRunner
from groundshift.core.phases.prescribe import PrescribePhaseRunner
from groundshift.core.reference.gaez_source import GaezDataNotFoundError, GaezSource
from groundshift.models.gaez_comparison_result import GaezComparisonResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.time_range import TimeRange
from groundshift.plugins.auto_registry import build_plugin_registry
from groundshift.regions.resolver import UnknownRegionError, region_countries, resolve_region

_PROFILES_DIR = Path(__file__).parents[1] / "crop_profiles"
_WORLDCLIM_DIR = Path(__file__).parents[1] / "data" / "worldclim" / "10m"
_ERA5_DIR = Path(__file__).parents[1] / "data" / "era5"
_SENTINEL2_DIR = Path(__file__).parents[1] / "data" / "sentinel2"
_LANDSAT_DIR = Path(__file__).parents[1] / "data" / "landsat"
_WORLDCLIM_FUTURE_DIR = Path(__file__).parents[1] / "data" / "worldclim" / "future"
_PLUGIN_DATA_DIR = Path(__file__).parents[1] / "data" / "plugin_data"
_CONTEXT_DIR = Path(__file__).parents[1] / "data" / "context"
_GAEZ_DIR = Path(__file__).parents[1] / "data" / "gaez"
_MONFREDA_DIR = Path(__file__).parents[1] / "data" / "monfreda"

_ERA5_TIME_RANGE = TimeRange(start=datetime(2015, 1, 1), end=datetime(2024, 12, 31))

# GAEZ v5's historical period: where we had no better basis, we follow FAO.
DEFAULT_BASELINE = "1981-2000"
# WorldClim's published normals; other periods are averaged from its
# historical monthly weather (download_worldclim_historical.py).
_WORLDCLIM_NORMALS_PERIOD = "1970-2000"
_CMIP6_TIME_RANGE = TimeRange(start=datetime(2015, 1, 1), end=datetime(2100, 12, 31))

_CMIP6_SCENARIOS = ["ssp245", "ssp585"]
_CMIP6_HORIZONS = [2040, 2060, 2100]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="groundshift",
        description="Crop climate suitability analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a suitability analysis.")
    run.add_argument("--crop", required=True, help="Crop profile id (e.g. coffee)")
    run.add_argument("--region", required=True, help="Named region (e.g. ethiopia)")
    run.add_argument(
        "--phase",
        required=True,
        choices=["describe", "predict", "prescribe"],
        help="Pipeline phase to execute.",
    )
    run.add_argument(
        "--source",
        default="worldclim",
        choices=["worldclim", "era5"],
        help="Climate data source (default: worldclim).",
    )
    run.add_argument(
        "--baseline",
        default=None,
        type=_baseline_period,
        help=(
            f"Period the current climate is averaged over, START-END within 1960-2021 "
            f"(default: {DEFAULT_BASELINE}, as FAO GAEZ v5). {_WORLDCLIM_NORMALS_PERIOD} "
            "uses WorldClim's published normals. Or a manifest .yaml describing your "
            "own monthly climate (see USAGE.md). WorldClim source only."
        ),
    )
    run.add_argument(
        "--imagery",
        nargs="+",
        default=None,
        choices=["sentinel2", "landsat"],
        help="Imagery source(s): sentinel2, landsat, or both.",
    )
    run.add_argument(
        "--gcm",
        nargs="+",
        default=DEFAULT_GCMS,
        help=(
            "CMIP6 climate model(s) for predict/prescribe; several are averaged. "
            f"Default: {' '.join(DEFAULT_GCMS)}."
        ),
    )
    run.add_argument(
        "--water",
        default="rainfed",
        choices=list(WATER_REGIMES),
        help=(
            "Water regime (default: rainfed). irrigated scores temperature and frost but "
            "not rainfall, and does not assess whether irrigation water will last."
        ),
    )
    run.add_argument(
        "--gaez",
        action="store_true",
        help="Compare suitability with FAO GAEZ v5 (1981–2000, low input, rain-fed).",
    )
    return parser


def _is_manifest(text: str) -> bool:
    return text.lower().endswith((".yaml", ".yml"))


def _baseline_period(text: str) -> str:
    if _is_manifest(text):
        if not Path(text).is_file():
            raise argparse.ArgumentTypeError(f"baseline manifest not found: {text}")
        return text
    try:
        parse_period(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text


def baseline_source(period: str | None = None) -> tuple[ClimateDataSource, TimeRange]:
    """The current-climate source and period: a WorldClim period or a manifest path.

    Shared with scripts (export_emerging.py) so every output uses one baseline.
    """
    period = period or DEFAULT_BASELINE
    elevation = WorldClimElevationSource(_WORLDCLIM_DIR)
    provider: MonthlyClimateProvider
    if _is_manifest(period):
        # An organisation's own data, averaged onto WorldClim's grid so that
        # altitude, projections, GAEZ and anchors line up cell for cell.
        try:
            provider = ManifestProvider(Path(period), grid=elevation)
        except ManifestError as exc:
            raise SystemExit(f"Baseline manifest: {exc}")
        start, end = provider.period
    else:
        start, end = parse_period(period)
        if period == _WORLDCLIM_NORMALS_PERIOD:
            provider = WorldClimNormalsProvider(_WORLDCLIM_DIR)
        else:
            provider = WorldClimHistoricalProvider(_WORLDCLIM_DIR, period)
    time_range = TimeRange(start=datetime(start, 1, 1), end=datetime(end, 12, 31))
    source = MonthlyClimateSource(provider, static=elevation, calculators=load_calculators())
    return source, time_range


def run_describe(args: argparse.Namespace) -> None:
    try:
        region = resolve_region(args.region)
    except UnknownRegionError:
        raise SystemExit(
            f"Unknown region '{args.region}'. "
            "Check groundshift/regions/resolver.py for available regions."
        )

    profile_path = Path(__file__).parents[1] / "crop_profiles" / f"{args.crop}.yaml"
    if not profile_path.exists():
        raise SystemExit(f"Crop profile not found: {profile_path}")

    if args.gaez and args.water != "rainfed":
        raise SystemExit(
            "--gaez compares with GAEZ v5's rain-fed, low-input layer, which answers a "
            "different question from an irrigated run; run --gaez without --water irrigated."
        )
    profile = _for_water(load_profile_from_yaml(profile_path), args.water)
    if args.source == "era5":
        if args.baseline is not None:
            raise SystemExit(
                "--baseline applies to --source worldclim; ERA5's period is set "
                "when its files are built (download_era5.py)."
            )
        source = ERA5Source(_ERA5_DIR)
        time_range = _ERA5_TIME_RANGE
    else:
        source, time_range = baseline_source(args.baseline)
    active_imagery = set(args.imagery or [])
    imagery_source = Sentinel2Source(_SENTINEL2_DIR) if "sentinel2" in active_imagery else None
    landsat_source = LandsatSource(_LANDSAT_DIR) if "landsat" in active_imagery else None
    runner = DescribePhaseRunner(
        source,
        build_plugin_registry(_PLUGIN_DATA_DIR),
        imagery_source=imagery_source,
        landsat_source=landsat_source,
        gaez_source=GaezSource(_GAEZ_DIR) if args.gaez else None,
    )
    try:
        result = runner.run(profile, region, time_range)
    except GaezDataNotFoundError as exc:
        raise SystemExit(f"{exc}\nRun: python scripts/ingest/download_gaez.py")
    except FileNotFoundError as exc:
        # Each source's message names the file and the command that fetches it.
        raise SystemExit(f"Required data not found: {exc}")
    except ManifestError as exc:
        raise SystemExit(f"Baseline data: {exc}")
    except UnsupportedVariableError as exc:
        raise SystemExit(
            f"Climate source '{args.source}' does not provide a variable the "
            f"{args.crop} profile scores: {exc}\nTry --source worldclim."
        )

    score = result.suitability.score.values
    finite = score[~np.isnan(score)]
    viable = finite[finite > 0]

    print("Groundshift — Describe phase")
    print(f"  crop:    {args.crop}")
    print(f"  region:  {args.region}")
    print(f"  baseline: {source.provenance_for(scored_variables(profile))}")
    _print_water(args.water)
    _print_caveats(profile)
    _print_plugins(result.suitability.plugins)
    print(f"  cells:   {len(finite)} scored, {len(viable)} viable (score > 0)")
    print(f"  score:   min={finite.min():.3f}  mean={finite.mean():.3f}  max={finite.max():.3f}")

    if result.divergence is not None:
        div = result.divergence.surface.values
        finite_div = div[~np.isnan(div)]
        if len(finite_div) > 0:
            print(
                f"  divergence (climate - observed):  "
                f"min={finite_div.min():.3f}  mean={finite_div.mean():.3f}  "
                f"max={finite_div.max():.3f}"
            )

    if result.trend is not None:
        slope = result.trend.slope.values
        finite_slope = slope[~np.isnan(slope)]
        if len(finite_slope) > 0:
            declining = int((finite_slope < 0).sum())
            improving = int((finite_slope > 0).sum())
            sign = "+" if finite_slope.mean() >= 0 else ""
            print(
                f"  trend (NDVI/year):  "
                f"mean={sign}{finite_slope.mean():.4f}  "
                f"declining={declining}  improving={improving} cells"
            )

    if args.gaez:
        _print_gaez_comparison(result.gaez_comparison)

    anchors = load_anchors_from_profile(profile)
    if anchors:
        crop_area, cells = _crop_area(profile, result.suitability.score)
        anchor_scores = score_anchors(
            result.suitability,
            anchors,
            water_regime=args.water,
            crop_area=crop_area,
            elevation=_anchor_elevation(anchors, region, time_range),
        )
        print()
        print("  calibration anchors:")
        print(f"    cells: {cells}")
        for a in anchor_scores:
            if a.not_checked:
                print(f"    [{a.anchor.role}] {a.anchor.name}: not judged ({a.not_checked})")
                continue
            score_str = f"{a.score:.3f}" if not math.isnan(a.score) else "n/a (outside region)"
            alert_str = "  *** ALERT ***" if a.alert_triggered else ""
            if a.expected_min is not None:
                threshold_str = f"  (expected >= {a.expected_min:.2f})"
            else:
                threshold_str = "  (stress reference — no floor)"
            print(f"    [{a.anchor.role}] {a.anchor.name}: {score_str}{threshold_str}{alert_str}")
            if a.basis:
                print(f"      {a.basis}")


def _anchor_elevation(anchors, region, time_range):
    """WorldClim elevation, the altitude every baseline uses, when an anchor is
    judged within an elevation band; otherwise None."""
    if all(anchor.elevation_m is None for anchor in anchors):
        return None
    try:
        return WorldClimElevationSource(_WORLDCLIM_DIR).fetch("altitude_m", region, time_range)
    except FileNotFoundError as exc:
        raise SystemExit(f"An anchor is judged within an elevation band. {exc}")


def _crop_area(profile: dict, grid) -> tuple[CropArea | None, str]:
    """The crop map on the score grid, and a line saying which cells anchors stand on."""
    crop = profile.get("monfreda_crop")
    if not crop:
        return None, "whole box (the profile names no crop in the crop map)"
    source = MonfredaSource(_MONFREDA_DIR)
    try:
        area = source.on_grid(crop, grid)
    except CropAreaDataNotFoundError:
        return (
            None,
            "whole box (crop map not downloaded: python scripts/ingest/download_monfreda.py)",
        )
    except ValueError as err:
        return None, f"whole box ({err})"
    return area, (
        f"where the crop is grown, from {source.provenance()}; "
        "the whole box where its census cannot place the crop"
    )


def future_source(gcms: list[str]) -> WorldClimFutureSource:
    """WorldClim CMIP6 projections, with the same calculator settings as the baseline."""
    return WorldClimFutureSource(
        _WORLDCLIM_FUTURE_DIR, _WORLDCLIM_DIR, gcms=gcms, calculators=load_calculators()
    )


_WATER_LINES = {
    "rainfed": "rain-fed (default; --water irrigated for irrigated farms)",
    "irrigated": "irrigated (rainfall not scored; water supply not assessed)",
}


def _for_water(profile: dict, regime: str) -> dict:
    # Rain-fed and irrigated runs answer different questions (core/envelope/water.py).
    try:
        return for_water_regime(profile, regime)
    except ValueError as exc:
        raise SystemExit(str(exc))


def _print_water(regime: str) -> None:
    print(f"  water:   {_WATER_LINES[regime]}")


def _plugins_of(*results: SuitabilityResult) -> list[str]:
    # The same plugin on the same data is listed once, in the order first met.
    return list(dict.fromkeys(line for r in results for line in r.plugins))


def _print_plugins(lines: tuple[str, ...] | list[str]) -> None:
    # Every output names its data: the plugins that changed these scores, and theirs.
    if not lines:
        print("  plugins: none")
        return
    print("  plugins:")
    for line in lines:
        print(f"    - {line}")


def _print_caveats(profile: dict) -> None:
    # How a growing season is scored, then what might not be true, said with
    # every result (core/envelope/ecocrop.py, core/envelope/caveats.py).
    season = profile["climate_envelope"].get("growing_season")
    if season:
        print(f"  growing season: {EcocropSeason.from_profile(season).calculator().definition}")
    winter = profile["climate_envelope"].get("winter_season")
    if winter:
        print(f"  winter season: {WinterSeason.from_profile(winter).calculator().definition}")
    if season and winter:
        print(
            "  seasons: each cell scores the better of the two, as GAEZ v4 scores wheat "
            "(the better of spring and winter wheat)"
        )
    caveats = profile_caveats(profile, load_calculators())
    if not caveats:
        print("  caveats: none")
        return
    print("  caveats:")
    for caveat in caveats:
        print(f"    - {caveat}")


def _climate_provenance(source: ClimateDataSource, profile: dict) -> str:
    # Every projection names the models that drove it (see ARCHITECTURE.md,
    # "Provenance"), so a hand-picked model cannot pass as the default; and
    # the definitions of the variables this crop scores, not every crop's.
    return f"  climate: {source.provenance_for(scored_variables(profile))}"


def _print_gaez_comparison(comparison: GaezComparisonResult | None) -> None:
    label = "  GAEZ v5 (1981–2000, low input, rain-fed):"
    if comparison is None:
        print(f"{label}  GAEZ v5 has no layer for this crop")
    elif comparison.n_cells == 0:
        print(f"{label}  no cells where both have a value")
    else:
        r = comparison.correlation
        r_text = "n/a" if math.isnan(r) else f"{r:.3f}"
        print(
            f"{label}  r={r_text}  "
            f"mean diff={comparison.mean_difference:+.3f}  "
            f"mean |diff|={comparison.mean_absolute_difference:.3f}  "
            f"({comparison.n_cells} cells; diff = Groundshift - GAEZ)"
        )


def run_predict(args: argparse.Namespace) -> None:
    try:
        region = resolve_region(args.region)
    except UnknownRegionError:
        raise SystemExit(
            f"Unknown region '{args.region}'. "
            "Check groundshift/regions/resolver.py for available regions."
        )

    profile_path = Path(__file__).parents[1] / "crop_profiles" / f"{args.crop}.yaml"
    if not profile_path.exists():
        raise SystemExit(f"Crop profile not found: {profile_path}")

    profile = _for_water(load_profile_from_yaml(profile_path), args.water)
    future = future_source(args.gcm)
    runner = PredictPhaseRunner(
        future,
        build_plugin_registry(_PLUGIN_DATA_DIR),
        scenarios=_CMIP6_SCENARIOS,
        horizons=_CMIP6_HORIZONS,
    )

    try:
        result = runner.run(profile, region, _CMIP6_TIME_RANGE)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"WorldClim CMIP6 data not found: {exc}\n"
            "Run: python scripts/ingest/download_worldclim_future.py"
        )

    print("Groundshift — Predict phase")
    print(f"  crop:    {args.crop}")
    print(f"  region:  {args.region}")
    print(_climate_provenance(future, profile))
    _print_water(args.water)
    _print_caveats(profile)
    # Each projection names its own; the same plugin on the same data is listed once.
    _print_plugins(_plugins_of(*(p.suitability for p in result.projections)))
    print()

    for proj in result.projections:
        score = proj.suitability.score.values
        finite = score[~np.isnan(score)]
        viable = finite[finite > 0]
        label = f"[{proj.scenario} / {period_label(proj.horizon_year)}]"
        print(
            f"  {label:<18}  "
            f"min={finite.min():.3f}  mean={finite.mean():.3f}  max={finite.max():.3f}  "
            f"viable={len(viable)} cells"
        )


def run_prescribe(args: argparse.Namespace) -> None:
    try:
        region = resolve_region(args.region)
    except UnknownRegionError:
        raise SystemExit(
            f"Unknown region '{args.region}'. "
            "Check groundshift/regions/resolver.py for available regions."
        )

    profile_path = Path(__file__).parents[1] / "crop_profiles" / f"{args.crop}.yaml"
    if not profile_path.exists():
        raise SystemExit(f"Crop profile not found: {profile_path}")

    profile = _for_water(load_profile_from_yaml(profile_path), args.water)
    baseline, baseline_range = baseline_source(args.baseline)
    future = future_source(args.gcm)

    try:
        describe_result = DescribePhaseRunner(
            baseline, build_plugin_registry(_PLUGIN_DATA_DIR)
        ).run(profile, region, baseline_range)
        predict_result = PredictPhaseRunner(
            future,
            build_plugin_registry(_PLUGIN_DATA_DIR),
            scenarios=_CMIP6_SCENARIOS,
            horizons=_CMIP6_HORIZONS,
        ).run(profile, region, _CMIP6_TIME_RANGE)
    except FileNotFoundError as exc:
        # Each source's message names the file and the command that fetches it.
        raise SystemExit(f"Required data not found: {exc}")
    except ManifestError as exc:
        raise SystemExit(f"Baseline data: {exc}")

    result = PrescribePhaseRunner().run(describe_result, predict_result)
    opportunity = GainZoneDetector().detect(describe_result, result)
    loss = LossZoneDetector().detect(describe_result, result)

    candidates = [
        for_water_regime(load_profile_from_yaml(p), args.water)
        for p in sorted(_PROFILES_DIR.glob("*.yaml"))
        if p.stem != args.crop
    ]
    transition = TransitionRecommender(candidates).recommend(profile)

    print("Groundshift — Prescribe phase")
    print(f"  crop:    {args.crop}")
    print(f"  region:  {args.region}")
    print(f"  baseline: {baseline.provenance_for(scored_variables(profile))}")
    print(_climate_provenance(future, profile))
    _print_water(args.water)
    _print_caveats(profile)
    _print_plugins(
        _plugins_of(
            describe_result.suitability, *(p.suitability for p in predict_result.projections)
        )
    )
    print()

    for proj in result.change_projections:
        delta = proj.delta.values
        finite = delta[~np.isnan(delta)]
        gaining = int((finite > 0).sum())
        losing = int((finite < 0).sum())
        mean_delta = finite.mean()
        sign = "+" if mean_delta >= 0 else ""
        label = f"[{proj.scenario} / {period_label(proj.horizon_year)}]"
        print(
            f"  {label:<18}  "
            f"gaining={gaining:>4}  losing={losing:>4}  "
            f"mean_delta={sign}{mean_delta:.3f}"
        )

    print()
    print("  opportunity zones (emerging — currently low suitability, meaningfully gaining):")
    for zone in opportunity.zones:
        cell_count = int(zone.mask.values.sum())
        label = f"[{zone.scenario} / {period_label(zone.horizon_year)}]"
        print(f"  {label:<18}  {cell_count:>4} cells  confidence={zone.confidence}")

    print()
    print("  loss zones (currently viable, meaningfully declining):")
    for zone in loss.zones:
        cell_count = int(zone.mask.values.sum())
        label = f"[{zone.scenario} / {period_label(zone.horizon_year)}]"
        print(f"  {label:<18}  {cell_count:>4} cells  confidence={zone.confidence}")

    print()
    print("  transition suggestions (crops with most similar climate envelopes):")
    for i, s in enumerate(transition.suggestions, 1):
        print(f"    {i}. {s.crop_name:<20}  overlap={s.overlap_score:.2f}")

    _print_context(args.region)


def _print_context(region_id: str) -> None:
    # Beside the recommendations, never multiplied into a score (core/context).
    print()
    print("  context (not scored):")
    try:
        block = LandTenureContext(_CONTEXT_DIR).block(region_countries(region_id))
    except FileNotFoundError:
        print(f"    land tenure: no data (run {INGEST_COMMAND})")
        return
    print(f"    {block.heading}")
    for line in block.lines:
        print(f"      {line}")


def _replace_what_the_console_cannot_show() -> None:
    # Output redirected to a file or pipe on Windows is written in the console's
    # code page (cp1252), which lacks characters found in place names such as
    # Karacadağ. They print as "?" rather than ending the run. A real console,
    # or UTF-8 mode (python -X utf8), shows them in full.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def main() -> None:
    _replace_what_the_console_cannot_show()
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.command == "run":
        if args.phase == "predict":
            run_predict(args)
        elif args.phase == "prescribe":
            run_prescribe(args)
        else:
            run_describe(args)


if __name__ == "__main__":
    main()
