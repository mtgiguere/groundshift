"""Export pre-computed opportunity zone results for the Groundshift API.

Writes data/results/emerging/{crop_id}_{region_id}.json — the file that
GET /api/v1/crops/{id}/emerging serves. Run after every prescribe pipeline
update to keep the API current.

It runs describe, predict (CMIP6 SSP2-4.5 and SSP5-8.5, 2021-2040, 2041-2060 and
2081-2100) and prescribe with the CLI's defaults, rain-fed, and keeps the
opportunity (gain) zones. With --imagery landsat, as with the CLI's, a zone's
confidence counts the Landsat trend in its cells, judged by --trend-rule
(significance by default) at --trend-alpha; without it every zone is "low"
(core/opportunity/zone_confidence.py). --restrend judges the zones on RESTREND's
residuals instead (--rain-window, --rain-fit), as the CLI's does. The JSON names
the baseline, the climate models, the imagery files, the trend rule and how the
rain was taken out, carries the crop's caveats, and
gives each zone what its cells showed of the trend. It reads the same data as
`groundshift run --phase prescribe`, the WorldClim baseline and CMIP6
projections among them (docs/USAGE.md).

Usage:
    python scripts/export_emerging.py --crop coffee --region ethiopia \
        [--imagery sentinel2 landsat] [--trend-rule both] [--trend-alpha 0.05] \
        [--restrend [--rain-window best] [--rain-fit log]]
"""

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from groundshift.cli import (
    IMAGERY,
    baseline_source,
    future_source,
    imagery_files,
    imagery_sources,
    rain_choice,
    refuse_trend_options_not_read,
    trend_rule_refused,
    without_rain,
)
from groundshift.core.envelope.calculators import load_calculators, load_et0
from groundshift.core.envelope.caveats import profile_caveats
from groundshift.core.envelope.climate_envelope import scored_variables
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.worldclim_future_source import (
    DATASET,
    DEFAULT_GCMS,
    period_label,
)
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.core.imagery.restrend import RAIN_FITS, RAIN_WINDOWS, RainChoice
from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
from groundshift.core.opportunity.trend_rules import ALPHA, DEFAULT_TREND_RULE, TREND_RULES
from groundshift.core.phases.describe import DescribePhaseRunner
from groundshift.core.phases.predict import PredictPhaseRunner
from groundshift.core.phases.prescribe import PrescribePhaseRunner
from groundshift.models.opportunity_zone import OpportunityZoneResult
from groundshift.models.time_range import TimeRange
from groundshift.models.zone_trend import ZoneTrend
from groundshift.plugins.registry import PluginRegistry
from groundshift.regions.resolver import UnknownRegionError, resolve_region

_PROFILES_DIR = Path(__file__).parent.parent / "crop_profiles"
_DEFAULT_RESULTS_DIR = Path(__file__).parent.parent / "data" / "results" / "emerging"

_CMIP6_TIME_RANGE = TimeRange(start=datetime(2015, 1, 1), end=datetime(2100, 12, 31))
_CMIP6_SCENARIOS = ["ssp245", "ssp585"]
_CMIP6_HORIZONS = [2040, 2060, 2100]


def _build_result_data(
    crop_id: str,
    region_id: str,
    opportunity: OpportunityZoneResult,
    *,
    gcms: list[str],
    baseline: str,
    caveats: list[str] | None = None,
    imagery: Sequence[str] = (),
    trend_rule: str = DEFAULT_TREND_RULE,
    trend_alpha: float | None = ALPHA,
    restrend: str | None = None,
) -> dict:
    """The exported JSON: provenance, then one entry per zone with its cell count,
    confidence, and what its cells showed of the Landsat trend (None without)."""
    return {
        "crop_id": crop_id,
        "region": region_id,
        # Provenance: the current climate that change is measured from.
        "baseline": baseline,
        # Scored rain-fed (core/envelope/water.py); irrigated suitability is a
        # different question and is not exported.
        "water": "rain-fed",
        # What might not be true about these zones (uncited limits, limits not scored).
        "caveats": list(caveats or []),
        # Provenance: the climate data and models behind these zones.
        "climate": {"dataset": DATASET, "models": list(gcms)},
        # Provenance: the imagery whose agreement zone confidence counts (none: "low").
        "imagery": list(imagery),
        # Provenance: how a zone's own Landsat trend was judged to agree
        # (core/opportunity/trend_rules.py); the level only for a rule with a test.
        "trend_rule": trend_rule,
        "trend_alpha": trend_alpha,
        # Provenance: how the rain was taken out of that trend (None: it was not).
        "restrend": restrend,
        "zones": [
            {
                "scenario": z.scenario,
                "horizon_year": z.horizon_year,
                "period": period_label(z.horizon_year),
                "cell_count": int(z.mask.values.sum()),
                "confidence": z.confidence,
                "trend": _trend(z.trend),
            }
            for z in opportunity.zones
        ],
    }


def _trend(trend: ZoneTrend | None) -> dict | None:
    """What a zone's cells showed: the median trend (NDVI a year), the size rule's
    floor and the significance test's p, each None where not had."""
    if trend is None:
        return None
    return {
        "slope": trend.slope,
        "floor": trend.floor,
        "p": trend.test.p if trend.test is not None else None,
    }


def _output_path(results_dir: Path, crop_id: str, region_id: str) -> Path:
    return results_dir / f"{crop_id}_{region_id}.json"


def export_emerging(
    crop_id: str,
    region_id: str,
    results_dir: Path = _DEFAULT_RESULTS_DIR,
    gcms: list[str] = DEFAULT_GCMS,
    imagery: Sequence[str] = (),
    trend_rule: str = DEFAULT_TREND_RULE,
    trend_alpha: float | None = None,
    restrend: RainChoice | None = None,
) -> Path:
    """Run the pipeline for one crop and region and write its JSON; returns the path.

    imagery names the imagery to read, as the CLI's --imagery does, and trend_rule
    and trend_alpha judge the zones' Landsat trend as its --trend-rule and
    --trend-alpha do (alpha 5% when None), on RESTREND's residuals under restrend
    as its --restrend does.

    Raises UnknownRegionError for an unknown region and FileNotFoundError when
    WorldClim data or a chosen imagery file is missing.
    """
    region = resolve_region(region_id)
    # The CLI's defaults (rain-fed, the crop's own way of judging rain, the default
    # baseline and calculator settings), so the API serves what `groundshift run` prints.
    profile = for_water_regime(load_profile_from_yaml(_PROFILES_DIR / f"{crop_id}.yaml"), "rainfed")
    baseline, baseline_range = baseline_source()
    sentinel2, landsat = imagery_sources(region_id, imagery)
    describe_result = DescribePhaseRunner(
        baseline, PluginRegistry(), imagery_source=sentinel2, landsat_source=landsat
    ).run(profile, region, baseline_range)

    predict_result = PredictPhaseRunner(
        future_source(gcms),
        PluginRegistry(),
        scenarios=_CMIP6_SCENARIOS,
        horizons=_CMIP6_HORIZONS,
    ).run(profile, region, _CMIP6_TIME_RANGE)

    prescribe_result = PrescribePhaseRunner().run(describe_result, predict_result)
    alpha = trend_alpha if trend_alpha is not None else ALPHA
    if restrend is not None:
        describe_result = without_rain(describe_result, region_id, restrend, alpha)
    detector = GainZoneDetector(trend_rule=trend_rule, alpha=alpha)
    opportunity = detector.detect(describe_result, prescribe_result)

    data = _build_result_data(
        crop_id,
        region_id,
        opportunity,
        gcms=gcms,
        baseline=baseline.provenance_for(scored_variables(profile)),
        caveats=profile_caveats(profile, load_calculators(), load_et0()),
        imagery=imagery_files(sentinel2, landsat),
        trend_rule=trend_rule,
        trend_alpha=alpha if trend_rule in ("significance", "both") else None,
        restrend=None if restrend is None else restrend.describe(alpha),
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    path = _output_path(results_dir, crop_id, region_id)
    path.write_text(json.dumps(data, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export emerging zone results for the API.")
    parser.add_argument("--crop", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    parser.add_argument("--gcm", nargs="+", default=DEFAULT_GCMS, help="CMIP6 climate model(s).")
    parser.add_argument(
        "--imagery", nargs="+", default=[], choices=IMAGERY, help="Imagery source(s), as the CLI's."
    )
    parser.add_argument("--trend-rule", default=None, choices=TREND_RULES, help="As the CLI's.")
    parser.add_argument("--trend-alpha", type=float, default=None, help="As the CLI's.")
    parser.add_argument("--restrend", action="store_true", help="As the CLI's.")
    parser.add_argument("--rain-window", default=None, choices=RAIN_WINDOWS, help="As the CLI's.")
    parser.add_argument("--rain-fit", default=None, choices=RAIN_FITS, help="As the CLI's.")
    args = parser.parse_args()
    refuse_trend_options_not_read(argparse.Namespace(phase="prescribe", **vars(args)))

    try:
        path = export_emerging(
            args.crop,
            args.region,
            results_dir=args.output_dir,
            gcms=args.gcm,
            imagery=args.imagery,
            trend_rule=args.trend_rule or DEFAULT_TREND_RULE,
            trend_alpha=args.trend_alpha,
            restrend=rain_choice(args),
        )
        print(f"Wrote {path}")
    except UnknownRegionError:
        raise SystemExit(f"Unknown region '{args.region}'.")
    except FileNotFoundError as exc:
        raise SystemExit(f"Required data not found: {exc}")
    except ValueError as exc:  # a trend rule the Landsat download cannot serve says why
        raise trend_rule_refused(args.trend_rule, exc)


if __name__ == "__main__":
    main()
