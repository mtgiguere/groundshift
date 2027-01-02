"""The `groundshift` command: `run` scores a crop in a named region, `list` names the choices.

Each phase prints a report naming the data, water regime, seasons, caveats and
plugins behind its scores; --out also writes the results as GIS files
(outputs/gis.py). Data are read from the repository's data/ folder, filled by
scripts/ingest (docs/USAGE.md).

- describe: the baseline climate (WorldClim, by default 1981-2000 as GAEZ v5;
  or ERA5; or an organisation's own data through a manifest), with optional
  imagery (--imagery), the GAEZ v5 comparison (--gaez) and the calibration
  anchors.
- predict: WorldClim CMIP6 projections, SSP2-4.5 and SSP5-8.5, for the 20-year
  periods ending 2040, 2060 and 2100.
- prescribe: the change between the two, opportunity and loss zones,
  alternative crops, and land tenure as context (not scored).

--source and --gaez are read by describe only (prescribe takes --source
worldclim, the default), --imagery and --baseline by describe and prescribe,
--gcm by predict and prescribe, and --trend-rule, --trend-alpha and --restrend
(with --rain-window and --rain-fit) by prescribe with --imagery landsat. A phase
refuses an option it does not read.
"""

import argparse
import contextlib
import io
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from groundshift.core.calibration.anchor_loader import load_anchors_from_profile
from groundshift.core.calibration.anchor_scorer import score_anchors
from groundshift.core.calibration.crop_area import (
    CropArea,
    CropAreaDataNotFoundError,
    MonfredaSource,
)
from groundshift.core.context.land_tenure import INGEST_COMMAND, LandTenureContext
from groundshift.core.envelope.agro_climatic import INPUT_LEVELS, with_input_level
from groundshift.core.envelope.calculators import load_calculators, load_et0
from groundshift.core.envelope.caveats import profile_caveats
from groundshift.core.envelope.cells_only import CellsOnlySource
from groundshift.core.envelope.climate_envelope import profile_seasons, scored_variables
from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.era5_source import ERA5Source
from groundshift.core.envelope.humidity import WorldClimHumiditySource
from groundshift.core.envelope.manifest_provider import ManifestError, ManifestProvider
from groundshift.core.envelope.monthly import MonthlyClimateProvider
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import RAINFALL_METHODS, WATER_REGIMES, for_water_regime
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
from groundshift.core.grid import on_grid
from groundshift.core.imagery.chirps import monthly_rain
from groundshift.core.imagery.landsat_source import LandsatSource
from groundshift.core.imagery.restrend import (
    RAIN_FITS,
    RAIN_WINDOWS,
    RainChoice,
    trend_without_rain,
)
from groundshift.core.imagery.sentinel2_source import Sentinel2Source
from groundshift.core.opportunity.alternatives import (
    AlternativesResult,
    Candidate,
    rank_alternatives,
    scoring_method,
)
from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
from groundshift.core.opportunity.loss_zone_detector import LossZoneDetector
from groundshift.core.opportunity.trend_rules import ALPHA, DEFAULT_TREND_RULE, TREND_RULES
from groundshift.core.phases.describe import DescribePhaseRunner
from groundshift.core.phases.predict import PredictPhaseRunner
from groundshift.core.phases.prescribe import PrescribePhaseRunner
from groundshift.core.reference.gaez_source import (
    CLIMATE_ONLY,
    GaezDataNotFoundError,
    GaezSource,
)
from groundshift.models.describe_result import DescribeResult
from groundshift.models.gaez_comparison_result import GaezComparisonResult
from groundshift.models.loss_zone import LossZoneResult
from groundshift.models.predict_result import PredictResult
from groundshift.models.suitability_result import SuitabilityResult
from groundshift.models.time_range import TimeRange
from groundshift.models.zone_trend import ZoneTrend
from groundshift.outputs.gis import GisOutput
from groundshift.plugins.auto_registry import build_plugin_registry
from groundshift.regions.resolver import (
    UnknownRegionError,
    region_countries,
    region_ids,
    resolve_region,
)

_PROFILES_DIR = Path(__file__).parents[1] / "crop_profiles"
_WORLDCLIM_DIR = Path(__file__).parents[1] / "data" / "worldclim" / "10m"
_ERA5_DIR = Path(__file__).parents[1] / "data" / "era5"
IMAGERY = ["sentinel2", "landsat"]
_SENTINEL2_DIR = Path(__file__).parents[1] / "data" / "sentinel2"
_LANDSAT_DIR = Path(__file__).parents[1] / "data" / "landsat"
_WORLDCLIM_FUTURE_DIR = Path(__file__).parents[1] / "data" / "worldclim" / "future"
_PLUGIN_DATA_DIR = Path(__file__).parents[1] / "data" / "plugin_data"
_CONTEXT_DIR = Path(__file__).parents[1] / "data" / "context"
_GAEZ_DIR = Path(__file__).parents[1] / "data" / "gaez"
_MONFREDA_DIR = Path(__file__).parents[1] / "data" / "monfreda"

# Not used to select data: ERA5Source reads the years its files average and names
# them in its provenance (download_era5.py builds 2015-2024 by default).
_ERA5_TIME_RANGE = TimeRange(start=datetime(2015, 1, 1), end=datetime(2024, 12, 31))

# GAEZ v5's historical period: where we had no better basis, we follow FAO.
DEFAULT_BASELINE = "1981-2000"
# WorldClim's published normals; other periods are averaged from its
# historical monthly weather (download_worldclim_historical.py).
_WORLDCLIM_NORMALS_PERIOD = "1970-2000"
# Each projection's scenario and horizon year choose its files
# (worldclim_future_source.py); this start and end do not.
_CMIP6_TIME_RANGE = TimeRange(start=datetime(2015, 1, 1), end=datetime(2100, 12, 31))

_CMIP6_SCENARIOS = ["ssp245", "ssp585"]
# The end years of WorldClim's 20-year periods: 2021-2040, 2041-2060, 2081-2100.
_CMIP6_HORIZONS = [2040, 2060, 2100]


def build_arg_parser() -> argparse.ArgumentParser:
    """The `run` and `list` subcommands and their options."""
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
        choices=IMAGERY,
        help="Imagery source(s): sentinel2, landsat, or both.",
    )
    run.add_argument(
        "--trend-rule",
        default=None,
        choices=TREND_RULES,
        help="prescribe with --imagery landsat: how a zone's own Landsat trend is judged to "
        f"agree with it: sign, size, significance or both ({DEFAULT_TREND_RULE}; "
        "core/opportunity/trend_rules.py)",
    )
    run.add_argument(
        "--trend-alpha",
        type=float,
        default=None,
        help=f"the significance test's level for --trend-rule significance or both ({ALPHA})",
    )
    run.add_argument(
        "--restrend",
        action="store_true",
        help="prescribe with --imagery landsat: judge each zone on RESTREND's residuals, the "
        "NDVI less what each year's CHIRPS rain explains (core/imagery/restrend.py)",
    )
    run.add_argument(
        "--rain-window",
        default=None,
        choices=RAIN_WINDOWS,
        help="--restrend's rain: each calendar year's, or each cell's best window (year)",
    )
    run.add_argument(
        "--rain-fit",
        default=None,
        choices=RAIN_FITS,
        help="--restrend's fit of NDVI on rain: linear, or on the log of rain (linear)",
    )
    run.add_argument(
        "--gcm",
        nargs="+",
        default=None,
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
            "not rainfall, and does not assess whether irrigation water will last; a crop "
            "with GAEZ's agro-climatic constraints still loses yield to a long wet "
            "season (fc3)."
        ),
    )
    run.add_argument(
        "--rainfall",
        default=None,
        choices=list(RAINFALL_METHODS),
        help=(
            "How a rain-fed run judges water (default: the crop's own). balance: GAEZ v4's "
            "crop water balance, day by day through each season (FAO-56 crop need, FAO-33 "
            "yield response), for crops that define one (for a perennial such as cacao, the "
            "growing period of GAEZ's reference balance); annual: the crop's rainfall limits, "
            "e.g. FAO Ecocrop's annual rainfall."
        ),
    )
    run.add_argument(
        "--inputs",
        default=None,
        choices=list(INPUT_LEVELS),
        help=(
            "GAEZ v4 input level for the agro-climatic constraints of crops that have them: "
            "yield lost to pests, diseases and weeds and to wet fields in a long wet season, "
            "less with more inputs (default: low, as most smallholders farm and as GAEZ v5's "
            "layer --gaez compares with)."
        ),
    )
    run.add_argument(
        "--gaez",
        action="store_true",
        help=(
            "Compare suitability with FAO GAEZ v5 (1981–2000, low input, rain-fed): its "
            "suitability index (soil and terrain included) and its climate-only layer."
        ),
    )
    run.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Also write the results to this folder as GIS files (GeoTIFF, GeoPackage) for "
            "QGIS, ArcGIS Pro or any GIS, with run.json and the report. Must be new or empty."
        ),
    )

    listing = sub.add_parser("list", help="List the crops, regions and options a run accepts.")
    listing.add_argument(
        "--json", action="store_true", help="As JSON, for programs such as the QGIS plugin."
    )
    return parser


def _choices() -> dict:
    # Read from where a run reads them: a profile added to crop_profiles/ or a
    # region added to the resolver is listed with no other change.
    crops = []
    for path in sorted(_PROFILES_DIR.glob("*.yaml")):
        profile = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        crops.append({"id": path.stem, "name": str(profile.get("name", path.stem))})
    regions = [{"id": r, "countries": [c.name for c in region_countries(r)]} for r in region_ids()]
    return {
        "crops": crops,
        "regions": regions,
        "phases": list(_RUNNERS),
        "water": list(WATER_REGIMES),
        "rainfall": list(RAINFALL_METHODS),
        "inputs": list(INPUT_LEVELS),
        "default_baseline": DEFAULT_BASELINE,
        "default_gcms": list(DEFAULT_GCMS),
    }


def run_list(args: argparse.Namespace) -> None:
    """Print the crops, regions, phases and water regimes; with --json, every choice and
    default, for programs such as the QGIS plugin."""
    choices = _choices()
    if args.json:
        print(json.dumps(choices, ensure_ascii=False, indent=1))
        return
    width = max((len(c["id"]) for c in choices["crops"]), default=0)
    print("crops:")
    for crop in choices["crops"]:
        print(f"  {crop['id']:<{width}}  {crop['name']}")
    width = max((len(r["id"]) for r in choices["regions"]), default=0)
    print("regions:")
    for region in choices["regions"]:
        print(f"  {region['id']:<{width}}  {', '.join(region['countries'])}")
    print(f"phases:  {', '.join(choices['phases'])}")
    print(f"water:   {', '.join(choices['water'])}")


def _is_manifest(text: str) -> bool:
    return text.lower().endswith((".yaml", ".yml"))


def _baseline_period(text: str) -> str:
    """--baseline's argparse type: a manifest file that exists, or a START-END period."""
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
    1970-2000 reads WorldClim's published normals, any other period its
    historical monthly weather. Exits (SystemExit) if the manifest is invalid.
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
    # Relative humidity from WorldClim's 1970-2000 vapour pressure, for every period:
    # WorldClim's historical weather carries none (core/envelope/humidity.py). ET0
    # by the run's method; Penman-Monteith's radiation, wind and humidity are held
    # the same way (core/envelope/et0.py).
    source = MonthlyClimateSource(
        provider,
        static=elevation,
        calculators=load_calculators(),
        held=WorldClimHumiditySource(_WORLDCLIM_DIR),
        et0=load_et0().worldclim(_WORLDCLIM_DIR),
    )
    return source, time_range


def run_describe(args: argparse.Namespace, gis: GisOutput | None = None) -> None:
    """Score the crop on the baseline climate and print the report; with gis, add its
    layers.

    Exits with a message (SystemExit) for an unknown region or crop, missing
    data, --gaez with --water irrigated, --baseline with --source era5, --gcm,
    or a source that lacks a variable the profile scores.
    """
    _refuse_options_not_read(args)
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
    profile = _for_water(load_profile_from_yaml(profile_path), args)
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
    imagery_source, landsat_source = imagery_sources(args.region, args.imagery)
    runner = DescribePhaseRunner(
        source,
        build_plugin_registry(_PLUGIN_DATA_DIR),
        imagery_source=imagery_source,
        landsat_source=landsat_source,
        gaez_source=GaezSource(_GAEZ_DIR) if args.gaez else None,
        gaez_climate_source=GaezSource(_GAEZ_DIR, mapset=CLIMATE_ONLY) if args.gaez else None,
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
    _print_water(args, profile)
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
        # On the score's cells, as the divergence is: the Landsat file covers the
        # region's whole box, neighbours included.
        score = result.suitability.score
        slope = on_grid(result.trend.slope, score).where(score.notnull()).values
        finite_slope = slope[~np.isnan(slope)]
        if len(finite_slope) > 0:
            declining = int((finite_slope < 0).sum())
            improving = int((finite_slope > 0).sum())
            sign = "+" if finite_slope.mean() >= 0 else ""
            print(
                f"  trend (NDVI/year):  "
                f"mean={sign}{finite_slope.mean():.4f}  "
                f"declining={declining}  improving={improving} of the region's scored cells"
            )

    if args.gaez:
        _print_gaez_comparisons(result)

    anchors = load_anchors_from_profile(profile)
    anchor_scores = []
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

    if gis is not None:
        baseline = source.provenance_for(scored_variables(profile))
        gis.about(**_about(args, profile, [baseline], result.suitability.plugins))
        gis.raster(
            "suitability",
            result.suitability.score,
            _suitability_what(args.crop, None),
            kind="suitability",
        )
        if result.divergence is not None:
            gis.raster(
                "divergence",
                result.divergence.surface,
                "climate suitability minus Sentinel-2 NDVI rescaled to 0-1: above 0, the "
                "climate scores higher than the vegetation seen",
                kind="divergence",
            )
        if result.trend is not None:
            gis.raster(
                "ndvi_trend",
                result.trend.slope,
                "Landsat NDVI trend, NDVI per year (least-squares slope over the archive)",
                kind="trend",
            )
        if anchor_scores:
            gis.anchors([_anchor_row(a) for a in anchor_scores])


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
    """WorldClim CMIP6 projections, with the same calculator and ET0 settings as the baseline."""
    return WorldClimFutureSource(
        _WORLDCLIM_FUTURE_DIR,
        _WORLDCLIM_DIR,
        gcms=gcms,
        calculators=load_calculators(),
        et0=load_et0().worldclim(_WORLDCLIM_DIR),
    )


_WATER_LINES = {
    "rainfed": "rain-fed (default; --water irrigated for irrigated farms)",
    "irrigated": "irrigated (rainfall not scored; water supply not assessed)",
}


def _for_water(profile: dict, args: argparse.Namespace) -> dict:
    # Rain-fed and irrigated runs answer different questions, and a rain-fed run
    # judges water by the crop water balance or by rainfall limits (core/envelope/water.py);
    # the input level sets the agro-climatic constraints (core/envelope/agro_climatic.py).
    try:
        result = for_water_regime(with_input_level(profile, args.inputs), args.water, args.rainfall)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if args.inputs and not result["climate_envelope"].get("agro_climatic_constraints"):
        raise SystemExit(
            "--inputs sets the agro-climatic constraints, which --rainfall annual drops (the "
            "profile's rainfall limits judge too much rain instead): leave out one or the other."
        )
    return result


def _candidate(profile: dict, args: argparse.Namespace) -> dict:
    # A crop compared in prescribe judges water the asked way where it can: a crop
    # without a water balance is judged by its rainfall limits under --rainfall balance,
    # and one without agro-climatic constraints has no input level to set.
    has_balance = bool(profile["climate_envelope"].get("water_balance"))
    rainfall = args.rainfall if args.rainfall != "balance" or has_balance else None
    if profile["climate_envelope"].get("agro_climatic_constraints"):
        profile = with_input_level(profile, args.inputs)
    return for_water_regime(profile, args.water, rainfall)


def _water_line(args: argparse.Namespace, profile: dict) -> str:
    # The regime, and for a rain-fed run how its rainfall was judged when there was a choice.
    line = _WATER_LINES[args.water]
    envelope = profile["climate_envelope"]
    constraints = envelope.get("agro_climatic_constraints")
    wetness = ""
    if constraints:
        chosen = f" (--inputs {args.inputs})" if args.inputs else ""
        land = " for irrigated land" if args.water == "irrigated" else ""
        wetness = (
            f"GAEZ v4's agro-climatic constraints{land} at {constraints['input_level']} "
            f"inputs{chosen}"
        )
    if args.water == "irrigated":
        return f"{line}; a long wet season judged by {wetness}" if wetness else line
    if envelope.get("water_balance"):
        how = (
            "--rainfall balance"
            if args.rainfall
            else "default; --rainfall annual for the profile's rainfall limits"
        )
        # The balance judges too little rain; the constraints, or the rainfall totals'
        # upper limits, too much.
        upper = [n for n in (envelope.get("thresholds") or {}) if n.endswith("_mm")]
        too_much = f", too much of it by the upper limits of {', '.join(upper)}" if upper else ""
        if wetness:
            too_much = f", too much of it by {wetness}"
        # A perennial's growing period is counted on GAEZ's reference balance; GAEZ
        # publishes no crop water need for perennials (core/envelope/perennial.py).
        balance = (
            "GAEZ v4's crop water balance"
            if envelope["water_balance"].get("crop_types")
            else "the growing period of GAEZ v4's reference water balance"
        )
        return f"{line}; rainfall judged by {balance}{too_much} ({how})"
    if args.rainfall == "annual":
        return f"{line}; rainfall judged by the profile's rainfall limits (--rainfall annual)"
    return line


def _print_water(args: argparse.Namespace, profile: dict) -> None:
    print(f"  water:   {_water_line(args, profile)}")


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


def _season_lines(profile: dict) -> list[str]:
    # How a growing season is scored (core/envelope/ecocrop.py, winter.py, gaez_profile.py,
    # perennial.py).
    seasons = profile_seasons(profile)
    lines = [f"{label}: {season.calculator().definition}" for label, season in seasons]
    if len(seasons) > 1:
        lines.append(
            "seasons: each cell scores the best of its seasons, as GAEZ v4 scores a crop by "
            'the best of its types (Table 4-3, e.g. "Maize (best of lmze, hmze and tmze)")'
        )
    water = next((season.water for _, season in seasons if season.water), None)
    if water is not None:
        lines.append(f"water balance: {water.describe()}")
    wetness = next((season.wetness for _, season in seasons if season.wetness), None)
    if wetness is not None:
        lines.append(f"agro-climatic constraints: {wetness.describe()}")
    return lines


def _caveat_lines(profile: dict) -> list[str]:
    # What might not be true, said with every result (core/envelope/caveats.py).
    return profile_caveats(profile, load_calculators(), load_et0())


def _print_caveats(profile: dict) -> None:
    for line in _season_lines(profile):
        print(f"  {line}")
    caveats = _caveat_lines(profile)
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


def _print_gaez_comparisons(result: DescribeResult) -> None:
    # Groundshift models climate; GAEZ's suitability index adds soil and
    # terrain. Both are shown so a difference can be traced to one or the other.
    print("  GAEZ v5 (1981–2000, low input, rain-fed; diff = Groundshift - GAEZ):")
    for label, comparison in (
        ("suitability index, soil and terrain included", result.gaez_comparison),
        ("climate only, agro-climatic constraints (fc0)", result.gaez_climate_comparison),
    ):
        print(f"    {label}:  {_comparison_text(comparison)}")


def _comparison_text(comparison: GaezComparisonResult | None) -> str:
    if comparison is None:
        return "GAEZ v5 has no layer for this crop"
    if comparison.n_cells == 0:
        return "no cells where both have a value"
    r = comparison.correlation
    r_text = "n/a" if math.isnan(r) else f"{r:.3f}"
    return (
        f"r={r_text}  mean diff={comparison.mean_difference:+.3f}  "
        f"mean |diff|={comparison.mean_absolute_difference:.3f}  ({comparison.n_cells} cells)"
    )


def _refuse_options_not_read(args: argparse.Namespace) -> None:
    """Exit with the reason (SystemExit) for an option the phase would not read,
    rather than run as if it had."""
    if args.phase == "describe" and args.gcm is not None:
        raise SystemExit(
            "--gcm chooses the climate models predict and prescribe project with; "
            "describe scores today's climate. Run describe without --gcm."
        )
    if args.phase in ("predict", "prescribe") and args.gaez:
        raise SystemExit(
            "--gaez compares today's suitability with FAO GAEZ v5 (1981-2000): run it "
            "with --phase describe."
        )
    refuse_trend_options_not_read(args)
    if args.phase == "prescribe" and args.source == "era5":
        raise SystemExit(
            "Prescribe measures change from WorldClim's baseline to its CMIP6 "
            "projections, which are downscaled to WorldClim: an ERA5 baseline would count "
            "the two datasets' differences as climate change. Run prescribe without "
            "--source era5."
        )
    if args.phase == "predict":
        for option, given, what in (
            ("--source", args.source == "era5", "chooses the climate describe scores"),
            ("--baseline", args.baseline is not None, "sets the period change is measured from"),
            ("--imagery", bool(args.imagery), "adds observed vegetation to describe and prescribe"),
        ):
            if given:
                raise SystemExit(
                    f"{option} {what}; predict scores WorldClim's CMIP6 projections alone. "
                    f"Run predict without {option}."
                )


def refuse_trend_options_not_read(args: argparse.Namespace) -> None:
    """--trend-rule, --trend-alpha and --restrend judge prescribe's zones against the
    Landsat trend: refused (SystemExit) in another phase or without --imagery
    landsat, and a level for a rule that reads no test or outside 0-1, and a rain
    option without --restrend. scripts/export_emerging.py checks its own options
    here too."""
    restrend = getattr(args, "restrend", False)
    rain = [
        o
        for o, v in (
            ("--rain-window", getattr(args, "rain_window", None)),
            ("--rain-fit", getattr(args, "rain_fit", None)),
        )
        if v is not None
    ]
    if rain and not restrend:
        raise SystemExit(f"{rain[0]} chooses how --restrend takes the rain out: add --restrend.")
    given = [
        o
        for o, v in (
            ("--trend-rule", args.trend_rule),
            ("--trend-alpha", args.trend_alpha),
            ("--restrend", restrend or None),
        )
        if v is not None
    ]
    if not given:
        return
    if args.phase != "prescribe":
        raise SystemExit(
            f"{given[0]} judges zones against the Landsat trend, and only prescribe draws "
            f"zones. Run {args.phase} without {given[0]}."
        )
    if "landsat" not in (args.imagery or []):
        raise SystemExit(
            f"{given[0]} judges zones against the Landsat trend: add --imagery landsat."
        )
    if args.trend_alpha is not None:
        rule = args.trend_rule or DEFAULT_TREND_RULE
        if rule not in ("significance", "both"):
            raise SystemExit(
                f"--trend-alpha sets the significance test's level, and the {rule} rule reads "
                "no test: choose --trend-rule significance or both, or leave it out."
            )
        if not 0 < args.trend_alpha < 1:
            raise SystemExit(f"--trend-alpha is a level between 0 and 1, not {args.trend_alpha:g}.")


def rain_choice(args: argparse.Namespace) -> RainChoice | None:
    """How --restrend takes the rain out, or None without it."""
    if not getattr(args, "restrend", False):
        return None
    return RainChoice(args.rain_window or "year", args.rain_fit or "linear")


def without_rain(describe_result: DescribeResult, region: str, choice: RainChoice, alpha: float):
    """describe_result with its Landsat trend made RESTREND's, from the region's
    CHIRPS rain. Refuses (SystemExit) without the rain file, or a trend it cannot
    take the rain out of. scripts/export_emerging.py calls it too."""
    try:
        rain = monthly_rain(region)
    except FileNotFoundError as exc:
        raise SystemExit(f"Required data not found: {exc}")
    if describe_result.trend is None:
        raise SystemExit("--restrend: this run has no Landsat trend to take the rain out of.")
    try:
        trend = trend_without_rain(describe_result.trend, rain, choice, alpha)
    except ValueError as exc:
        raise SystemExit(f"--restrend: {exc}")
    return replace(describe_result, trend=trend)


def trend_rule_refused(chosen: str | None, exc: ValueError) -> SystemExit:
    """The SystemExit for a trend rule the Landsat download cannot serve (exc says
    why): it names the rule chosen, or says the default was used and that sign
    reads the trend alone. scripts/export_emerging.py raises it too."""
    if chosen is not None:
        return SystemExit(f"--trend-rule {chosen}: {exc}")
    return SystemExit(
        f"--trend-rule {DEFAULT_TREND_RULE} (the default): {exc}; or choose --trend-rule "
        "sign, which reads the trend alone (where there is no trend it agrees about half "
        "the time; docs/ARCHITECTURE.md, Phase 3)"
    )


def _zone_evidence(trend: ZoneTrend | None) -> str:
    """What a zone's own cells showed of the Landsat trend, for its report line."""
    if trend is None:
        return ""
    if trend.slope is None:
        return "  no trend in its cells"
    text = f"  trend {trend.slope:+.4f} NDVI/yr"
    if trend.floor is not None:
        text += f", floor {trend.floor:.4f}"
    if trend.test is not None:
        text += f", p={trend.test.p:.2g}"
    return text


def imagery_sources(
    region: str, chosen: Sequence[str] | None
) -> tuple[Sentinel2Source | None, LandsatSource | None]:
    """The region's Sentinel-2 NDVI and Landsat trend, each if chosen (--imagery)."""
    active = set(chosen or [])
    sentinel2 = Sentinel2Source(_SENTINEL2_DIR, region) if "sentinel2" in active else None
    landsat = LandsatSource(_LANDSAT_DIR, region) if "landsat" in active else None
    return sentinel2, landsat


def imagery_files(sentinel2: Sentinel2Source | None, landsat: LandsatSource | None) -> list[str]:
    """The names of the imagery files these sources read."""
    return [s.path(v).name for s, v in ((sentinel2, "ndvi"), (landsat, "ndvi_trend")) if s]


def run_predict(args: argparse.Namespace, gis: GisOutput | None = None) -> None:
    """Score the crop under each CMIP6 scenario and period (the --gcm models averaged)
    and print the report; with gis, add a layer for each."""
    _refuse_options_not_read(args)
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

    profile = _for_water(load_profile_from_yaml(profile_path), args)
    future = future_source(args.gcm or DEFAULT_GCMS)
    runner = PredictPhaseRunner(
        future,
        build_plugin_registry(_PLUGIN_DATA_DIR),
        scenarios=_CMIP6_SCENARIOS,
        horizons=_CMIP6_HORIZONS,
    )

    try:
        result = runner.run(profile, region, _CMIP6_TIME_RANGE)
    except FileNotFoundError as exc:
        # Each source's message names the file and the command that fetches it.
        raise SystemExit(f"Required data not found: {exc}")

    print("Groundshift — Predict phase")
    print(f"  crop:    {args.crop}")
    print(f"  region:  {args.region}")
    print(_climate_provenance(future, profile))
    _print_water(args, profile)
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

    if gis is not None:
        climate = future.provenance_for(scored_variables(profile))
        plugins = _plugins_of(*(p.suitability for p in result.projections))
        gis.about(**_about(args, profile, [climate], plugins))
        for proj in result.projections:
            gis.raster(
                f"suitability_{_projection_tag(proj.scenario, proj.horizon_year)}",
                proj.suitability.score,
                _suitability_what(args.crop, (proj.scenario, proj.horizon_year)),
                kind="suitability",
            )


def run_prescribe(args: argparse.Namespace, gis: GisOutput | None = None) -> None:
    """Compare the baseline with each projection and print the change, the opportunity
    and loss zones, the alternative crops and the land tenure context; with gis,
    add their layers.

    The baseline is scored with the imagery --imagery asks for. A zone's confidence
    counts the CMIP6 signal, "low", and the Landsat trend in the zone's own cells,
    "medium" where it agrees by --trend-rule (significance by default;
    core/opportunity/trend_rules.py); the Sentinel-2 divergence is not counted
    (core/opportunity/zone_confidence.py). Each zone's line shows what its cells
    showed: the trend, and the size rule's floor and the test's p where the
    download kept each year's NDVI. The other crops are scored on the same
    projections, under this run's water regime and input level, and ranked by
    their mean score in each loss zone (core/opportunity/alternatives.py).
    """
    _refuse_options_not_read(args)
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

    profile = _for_water(load_profile_from_yaml(profile_path), args)
    baseline, baseline_range = baseline_source(args.baseline)
    future = future_source(args.gcm or DEFAULT_GCMS)
    imagery_source, landsat_source = imagery_sources(args.region, args.imagery)

    try:
        describe_result = DescribePhaseRunner(
            baseline,
            build_plugin_registry(_PLUGIN_DATA_DIR),
            imagery_source=imagery_source,
            landsat_source=landsat_source,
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
    rule = args.trend_rule or DEFAULT_TREND_RULE
    alpha = args.trend_alpha if args.trend_alpha is not None else ALPHA
    restrend = rain_choice(args)
    if restrend is not None:
        describe_result = without_rain(describe_result, args.region, restrend, alpha)
    gain_detector = GainZoneDetector(trend_rule=rule, alpha=alpha)
    loss_detector = LossZoneDetector(trend_rule=rule, alpha=alpha)
    try:
        opportunity = gain_detector.detect(describe_result, result)
        loss = loss_detector.detect(describe_result, result)
    except ValueError as exc:  # a rule the Landsat download cannot serve says why
        raise trend_rule_refused(args.trend_rule, exc)
    alternatives, not_scored = _alternatives(args, profile, region, future, predict_result, loss)

    print("Groundshift — Prescribe phase")
    print(f"  crop:    {args.crop}")
    print(f"  region:  {args.region}")
    print(f"  baseline: {baseline.provenance_for(scored_variables(profile))}")
    print(_climate_provenance(future, profile))
    imagery = imagery_files(imagery_source, landsat_source)
    if imagery:
        level = f", alpha {alpha:g}" if rule in ("significance", "both") else ""
        rain = (
            ""
            if restrend is None
            else f", on RESTREND's residuals ({restrend.label()}; CHIRPS v3, "
            f"chirps_monthly_{args.region}.tif)"
        )
        print(
            f"  imagery: {', '.join(imagery)} (zone confidence counts the Landsat trend in "
            f"each zone's cells by the {rule} rule{level}{rain}; the Sentinel-2 divergence is "
            "mapped by describe, not counted)"
        )
    _print_water(args, profile)
    _print_caveats(profile)
    plugins = _plugins_of(
        describe_result.suitability, *(p.suitability for p in predict_result.projections)
    )
    _print_plugins(plugins)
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
        print(
            f"  {label:<18}  {cell_count:>4} cells  confidence={zone.confidence}"
            f"{_zone_evidence(zone.trend)}"
        )

    print()
    print("  loss zones (currently viable, meaningfully declining):")
    for zone in loss.zones:
        cell_count = int(zone.mask.values.sum())
        label = f"[{zone.scenario} / {period_label(zone.horizon_year)}]"
        print(
            f"  {label:<18}  {cell_count:>4} cells  confidence={zone.confidence}"
            f"{_zone_evidence(zone.trend)}"
        )

    _print_alternatives(profile["name"], alternatives, not_scored)

    context = _context_lines(args.region)
    _print_context(context)

    if gis is not None:
        data = [
            baseline.provenance_for(scored_variables(profile)),
            future.provenance_for(scored_variables(profile)),
        ]
        gis.about(**_about(args, profile, data, plugins, context=context))
        gis.raster(
            "suitability_baseline",
            describe_result.suitability.score,
            _suitability_what(args.crop, None),
            kind="suitability",
        )
        for proj, gain, lose in zip(result.change_projections, opportunity.zones, loss.zones):
            tag = _projection_tag(proj.scenario, proj.horizon_year)
            when = f"{proj.scenario} {period_label(proj.horizon_year)}"
            gis.raster(
                f"change_{tag}",
                proj.delta,
                f"change in {args.crop} suitability, baseline climate to {when} (-1 to +1)",
                kind="change",
            )
            for kind, zone, detector in (
                ("opportunity", gain, gain_detector),
                ("loss", lose, loss_detector),
            ):
                # A cell with no score is unknown, not "not a zone".
                gis.raster(
                    f"{kind}_{tag}",
                    zone.mask.where(proj.delta.notnull()),
                    f"{kind} zone, {when}: 1 = {detector.definition}; 0 = not; blank = no data",
                    kind=kind,
                )


def _alternatives(
    args: argparse.Namespace,
    profile: dict,
    region,
    future: ClimateDataSource,
    predict_result: PredictResult,
    loss: LossZoneResult,
) -> tuple[AlternativesResult | None, list[tuple[str, str]]]:
    # Every other crop scored under its water regime and input level and ranked where
    # this crop is losing; None when no projection has a loss zone. Each is scored on
    # a zone's cells alone (core/envelope/cells_only.py): the same scores there, at
    # a fraction of the time. A crop whose data or settings fail is named with why.
    zones = [zone for zone in loss.zones if zone.mask.values.any()]
    if not zones:
        return None, []
    paths = sorted(_PROFILES_DIR.glob("*.yaml"))
    others = [load_profile_from_yaml(p) for p in paths if p.stem != args.crop]
    print(
        f"Scoring {len(others)} other crops on the cells of {len(zones)} loss zones, to rank "
        f"them where {args.crop} is losing...",
        file=sys.stderr,
        flush=True,
    )

    def failure(exc: Exception) -> str:
        # A message may name its fix on a second line: keep it, on one line.
        return " ".join(str(exc).split("\n"))

    prepared, failed = {}, {}
    for other in others:
        try:
            prepared[other["crop_id"]] = _candidate(other, args)
        except ValueError as exc:
            failed[other["crop_id"]] = failure(exc)
    scored = {crop_id: [] for crop_id in prepared}
    registry = build_plugin_registry(_PLUGIN_DATA_DIR)
    # Zone by zone, so each projection's climate is read once for every crop.
    for zone in zones:
        runner = PredictPhaseRunner(
            CellsOnlySource(future, zone.mask),
            registry,
            scenarios=[zone.scenario],
            horizons=[zone.horizon_year],
        )
        for crop_id, other in prepared.items():
            if crop_id in failed:
                continue
            try:
                result = runner.run(other, region, _CMIP6_TIME_RANGE)
            except (FileNotFoundError, ValueError) as exc:
                failed[crop_id] = failure(exc)
                continue
            # The runner scores this zone's scenario and period alone.
            scored[crop_id] += result.projections
    candidates = [
        Candidate(crop_id, other["name"], scoring_method(other), PredictResult(scored[crop_id]))
        for crop_id, other in prepared.items()
        if crop_id not in failed
    ]
    not_scored = [(o["name"], failed[o["crop_id"]]) for o in others if o["crop_id"] in failed]
    current = Candidate(
        profile["crop_id"], profile["name"], scoring_method(profile), predict_result
    )
    return rank_alternatives(loss, candidates, current=current), not_scored


def _mean_text(mean: float | None, partial: bool) -> str:
    if mean is None:
        return "—"  # no loss zone in this projection
    if math.isnan(mean):
        return "n/a"
    return f"{mean:.2f}{'*' if partial else ''}"


def _print_alternatives(
    crop_name: str, result: AlternativesResult | None, not_scored: list[tuple[str, str]]
) -> None:
    print()
    if result is None:
        print("  alternatives: no loss zone in any projection, so none to rank")
        return
    print(
        f"  alternatives where {crop_name} is losing "
        "(each crop's mean projected suitability over the zone's cells, 0-1):"
    )
    rows = [(f"    {result.current.crop_name} itself", result.current)]
    rows += [(f"    {i}. {row.crop_name}", row) for i, row in enumerate(result.ranked, 1)]
    width = max(len(label) for label, _ in rows + [("    loss zone cells", None)]) + 2
    column = 11
    print(" " * width + "".join(f"{s:>{column}}" for s, _ in result.columns))
    print(" " * width + "".join(f"{period_label(h):>{column}}" for _, h in result.columns))
    cells = "".join(f"{n:>{column}}" for n in result.zone_cells)
    print(f"{'    loss zone cells':<{width}}{cells}")
    for label, row in rows:
        cells = "".join(
            f"{_mean_text(m, p):>{column}}" for m, p in zip(row.means, row.partial, strict=True)
        )
        print(f"{label:<{width}}{cells}  {row.method}")
    for name, reason in not_scored:
        print(f"    not scored: {name}: {reason}")
    if any(any(row.partial) for _, row in rows):
        print("    * the crop has no score for some of the zone's cells, which its mean leaves out")
    print(
        "    ranked by the average of the columns; — marks a projection with no loss zone, "
        "n/a a crop with no score in the zone"
    )
    methods = list(dict.fromkeys(row.method for _, row in rows))
    if len(methods) > 1:
        print(
            f"    scored different ways ({', '.join(methods)}): all run 0-1 but are not the "
            "same scale, so compare crops scored the same way first"
        )


def _context_lines(region_id: str) -> list[str]:
    # Beside the recommendations, never multiplied into a score (core/context):
    # a heading, then one line per country.
    try:
        block = LandTenureContext(_CONTEXT_DIR).block(region_countries(region_id))
    except FileNotFoundError:
        return [f"land tenure: no data (run {INGEST_COMMAND})"]
    return [block.heading, *block.lines]


def _print_context(lines: list[str]) -> None:
    print()
    print("  context (not scored):")
    heading, *rest = lines
    print(f"    {heading}")
    for line in rest:
        print(f"      {line}")


def _about(args: argparse.Namespace, profile: dict, data: list[str], plugins, **extra) -> dict:
    # What every GIS layer of a run carries: the provenance the console prints.
    return {
        "crop": args.crop,
        "region": args.region,
        "phase": args.phase,
        "water": _water_line(args, profile),
        "data": list(data),
        # Nothing when the crop is scored year-round, as the console prints nothing.
        **({"seasons": seasons} if (seasons := _season_lines(profile)) else {}),
        "caveats": _caveat_lines(profile),
        "plugins": list(plugins),
        **extra,
    }


def _projection_tag(scenario: str, horizon_year: int) -> str:
    return f"{scenario}_{period_label(horizon_year)}"


def _suitability_what(crop: str, projection: tuple[str, int] | None) -> str:
    if projection is None:
        return f"{crop} suitability, baseline climate, 0 (unsuitable) to 1"
    scenario, horizon_year = projection
    return f"{crop} suitability, {scenario} {period_label(horizon_year)}, 0 (unsuitable) to 1"


def _anchor_row(a) -> tuple[tuple[float, float, float, float], dict]:
    box = a.anchor.region
    return (
        (box.min_lon, box.min_lat, box.max_lon, box.max_lat),
        {
            "name": a.anchor.name,
            "role": a.anchor.role,
            "score": None if math.isnan(a.score) else float(a.score),
            "expected_min": a.expected_min,
            "alert": bool(a.alert_triggered),
            "basis": a.basis,
            # As the console says it: why there is no score.
            "not_judged": a.not_checked or ("outside region" if math.isnan(a.score) else ""),
        },
    )


class _Tee(io.TextIOBase):
    # The report goes to the console as it is printed and into report.txt.
    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, text: str) -> int:
        for stream in self._streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


_RUNNERS = {"describe": run_describe, "predict": run_predict, "prescribe": run_prescribe}


def _run(args: argparse.Namespace) -> None:
    """Run the phase; with --out, copy the report into the folder and write the files
    once the phase has finished."""
    runner = _RUNNERS[args.phase]
    if args.out is None:
        runner(args)
        return
    try:
        # Groundshift's grids are longitude/latitude; ERA5's carry no CRS of their own.
        gis = GisOutput(args.out, crs_if_unset="EPSG:4326")
    except FileExistsError as exc:
        raise SystemExit(str(exc))
    report = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, report)):
        runner(args, gis)
    gis.finish(report.getvalue())
    print(f"  files:   {args.out} (run.json lists each layer)")


def _replace_what_the_console_cannot_show() -> None:
    # Output redirected to a file or pipe on Windows is written in the console's
    # code page (cp1252), which lacks characters found in place names such as
    # Karacadağ. They print as "?" rather than ending the run. A real console,
    # or UTF-8 mode (python -X utf8), shows them in full.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")


def main() -> None:
    """The `groundshift` command's entry point (pyproject.toml, [project.scripts])."""
    _replace_what_the_console_cannot_show()
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.command == "run":
        _run(args)
    elif args.command == "list":
        run_list(args)


if __name__ == "__main__":
    main()
