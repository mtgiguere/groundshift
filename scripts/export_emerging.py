"""Export pre-computed opportunity zone results for the Groundshift API.

Writes data/results/emerging/{crop_id}_{region_id}.json — the file that
GET /api/v1/crops/{id}/emerging serves. Run after every prescribe pipeline
update to keep the API current.

It runs describe, predict (CMIP6 SSP2-4.5 and SSP5-8.5, 2021-2040, 2041-2060 and
2081-2100) and prescribe with the CLI's defaults, rain-fed, and keeps the
opportunity (gain) zones. The JSON names the baseline and the climate models,
and carries the crop's caveats. It reads the same data as
`groundshift run --phase prescribe`, the WorldClim baseline and CMIP6
projections among them (docs/USAGE.md).

Usage:
    python scripts/export_emerging.py --crop coffee --region ethiopia
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from groundshift.cli import baseline_source, future_source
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
from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
from groundshift.core.phases.describe import DescribePhaseRunner
from groundshift.core.phases.predict import PredictPhaseRunner
from groundshift.core.phases.prescribe import PrescribePhaseRunner
from groundshift.models.opportunity_zone import OpportunityZoneResult
from groundshift.models.time_range import TimeRange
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
) -> dict:
    """The exported JSON: provenance, then one entry per zone with its cell count."""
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
        "zones": [
            {
                "scenario": z.scenario,
                "horizon_year": z.horizon_year,
                "period": period_label(z.horizon_year),
                "cell_count": int(z.mask.values.sum()),
                "confidence": z.confidence,
            }
            for z in opportunity.zones
        ],
    }


def _output_path(results_dir: Path, crop_id: str, region_id: str) -> Path:
    return results_dir / f"{crop_id}_{region_id}.json"


def export_emerging(
    crop_id: str,
    region_id: str,
    results_dir: Path = _DEFAULT_RESULTS_DIR,
    gcms: list[str] = DEFAULT_GCMS,
) -> Path:
    """Run the pipeline for one crop and region and write its JSON; returns the path.

    Raises UnknownRegionError for an unknown region and FileNotFoundError when
    WorldClim data is missing.
    """
    region = resolve_region(region_id)
    # The CLI's defaults (rain-fed, the crop's own way of judging rain, the default
    # baseline and calculator settings), so the API serves what `groundshift run` prints.
    profile = for_water_regime(load_profile_from_yaml(_PROFILES_DIR / f"{crop_id}.yaml"), "rainfed")
    baseline, baseline_range = baseline_source()
    describe_result = DescribePhaseRunner(baseline, PluginRegistry()).run(
        profile, region, baseline_range
    )

    predict_result = PredictPhaseRunner(
        future_source(gcms),
        PluginRegistry(),
        scenarios=_CMIP6_SCENARIOS,
        horizons=_CMIP6_HORIZONS,
    ).run(profile, region, _CMIP6_TIME_RANGE)

    prescribe_result = PrescribePhaseRunner().run(describe_result, predict_result)
    opportunity = GainZoneDetector().detect(describe_result, prescribe_result)

    data = _build_result_data(
        crop_id,
        region_id,
        opportunity,
        gcms=gcms,
        baseline=baseline.provenance_for(scored_variables(profile)),
        caveats=profile_caveats(profile, load_calculators(), load_et0()),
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
    args = parser.parse_args()

    try:
        path = export_emerging(args.crop, args.region, results_dir=args.output_dir, gcms=args.gcm)
        print(f"Wrote {path}")
    except UnknownRegionError:
        raise SystemExit(f"Unknown region '{args.region}'.")
    except FileNotFoundError as exc:
        raise SystemExit(f"Required data not found: {exc}")


if __name__ == "__main__":
    main()
