"""Check Hargreaves ET0 against FAO-56 Penman-Monteith, as FAO-56 asks.

Groundshift computes ET0 by FAO-56 Penman-Monteith (Eq. 6) unless
climate_variables.yaml chooses Hargreaves (Eq. 52), which needs temperature
alone. FAO-56 (Allen et al. 1998) asks that Hargreaves be checked against
Penman-Monteith in each new region. This script does that on WorldClim 2.1's
1970-2000 normals, the only WorldClim period with radiation, wind and vapour
pressure, and reports how far Hargreaves runs from Penman-Monteith, what the
difference does to the dry-month count and, with --crop, to a crop's scores.
Its figures are the Hargreaves caveat's (core/envelope/et0.py).

Penman-Monteith is computed as a run computes it (core/envelope/et0.py), with
the wind read at the height climate_variables.yaml states, unless
--wind-height-m gives another; a run set to Hargreaves states none, so the
check then needs --wind-height-m.

Inputs: WorldClim 2.1 at 10 arc-minutes, 1970-2000, from
python scripts/ingest/download_worldclim.py.

Usage:
    python -m scripts.check_et0 ethiopia colombia central_america
    python -m scripts.check_et0 ethiopia --crop coffee
"""

import argparse
from datetime import datetime
from pathlib import Path

from groundshift.core.envelope.calculators import DEFAULT_SETTINGS_PATH, load_calculators, load_et0
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.et0 import (
    Et0Method,
    Hargreaves,
    PenmanMonteith,
    WorldClimPenmanMonteithData,
)
from groundshift.core.envelope.humidity import WorldClimHumiditySource
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.water_balance import dry_months
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange
from groundshift.regions.resolver import resolve_region
from scripts.ingest.download_worldclim import DATA_DIR, _monthly_filenames

_PROFILES_DIR = Path(__file__).parents[1] / "crop_profiles"
_PERIOD = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))


def input_filenames(resolution: str = "10m") -> list[str]:
    """Every WorldClim file the check reads: the monthly normals and elevation."""
    return [*_monthly_filenames(resolution), f"wc2.1_{resolution}_elev.tif"]


def wind_height_m(stated: float | None, settings_path: Path = DEFAULT_SETTINGS_PATH) -> float:
    """The wind's measurement height: as stated, else the run's setting."""
    if stated is not None:
        return stated
    setting = load_et0(settings_path)
    if setting.wind_height_m is None:
        raise SystemExit(
            "The run's ET0 is Hargreaves, which reads no wind: state the wind's height "
            "for Penman-Monteith with --wind-height-m."
        )
    return setting.wind_height_m


def _methods(data_dir: Path, height: float) -> dict[str, Et0Method]:
    """Both methods by name; Penman-Monteith on WorldClim's held 1970-2000 normals."""
    data = WorldClimPenmanMonteithData(data_dir, wind_height_m=height)
    return {"Hargreaves": Hargreaves(), "Penman-Monteith": PenmanMonteith(data)}


def _fraction() -> float:
    """The share of ET0 below which the run's dry_months calculator counts a month dry."""
    calculators = load_calculators()
    return calculators["dry_months"].compute.keywords["fraction"]


def region_stats(name: str, data_dir: Path, height: float) -> dict:
    """Median annual ET0 (mm) by both methods over cells where both dry-month counts
    are known, and how the dry-month count changes: the share of those cells (0-1)
    whose count differs, and the mean of Hargreaves' count minus Penman-Monteith's
    (months)."""
    region = resolve_region(name)
    climate = WorldClimNormalsProvider(data_dir).monthly(region)
    totals = {k: m.monthly(climate, region) for k, m in _methods(data_dir, height).items()}
    counts = {k: dry_months(climate, fraction=_fraction(), et0=v) for k, v in totals.items()}
    known = counts["Hargreaves"].notnull() & counts["Penman-Monteith"].notnull()
    change = (counts["Hargreaves"] - counts["Penman-Monteith"]).where(known)
    return {
        "wind_height_m": height,
        "cells": int(known.sum()),
        "hargreaves_mm": float(totals["Hargreaves"].sum("month").where(known).median()),
        "penman_monteith_mm": float(totals["Penman-Monteith"].sum("month").where(known).median()),
        "share_changed": float((change != 0).where(known).mean()),
        "mean_change": float(change.mean()),
    }


def compare_region(name: str, data_dir: Path, height: float) -> list[str]:
    """The report line for one region (region_stats)."""
    s = region_stats(name, data_dir, height)
    h, pm = s["hargreaves_mm"], s["penman_monteith_mm"]
    return [
        f"{name}: median annual ET0 Hargreaves {h:.0f} mm, Penman-Monteith {pm:.0f} mm "
        f"(Hargreaves {h / pm - 1:+.0%}); dry-month count differs in "
        f"{s['share_changed']:.0%} of {s['cells']} cells, mean Hargreaves - PM "
        f"{s['mean_change']:+.2f} months"
    ]


def compare_crop(crop: str, regions: list[str], data_dir: Path, height: float) -> list[str]:
    """The crop's mean rain-fed score, 1970-2000, by each method: over each calibration
    anchor's whole box, then over each region."""
    profile = for_water_regime(load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml"), "rainfed")
    places = {
        f"{a['name']} (whole box)": BoundingBox(
            min_lon=a["bbox"][0], min_lat=a["bbox"][1], max_lon=a["bbox"][2], max_lat=a["bbox"][3]
        )
        for a in profile.get("calibration_anchors", [])
    }
    places.update({f"{r} (mean)": resolve_region(r) for r in regions})
    provider = WorldClimNormalsProvider(data_dir)
    sources = {
        label: MonthlyClimateSource(
            provider,
            static=WorldClimElevationSource(data_dir),
            calculators=load_calculators(),
            held=WorldClimHumiditySource(data_dir),
            et0=method,
        )
        for label, method in _methods(data_dir, height).items()
    }
    lines = [f"{crop}, mean score, 1970-2000:"]
    for place, box in places.items():
        scores = [
            float(compute_envelope(profile, s, box, _PERIOD).mean()) for s in sources.values()
        ]
        lines.append(f"  {place}: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(sources, scores)))
    return lines


def main(argv: list[str] | None = None, data_dir: Path = DATA_DIR) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("regions", nargs="*", default=[])
    parser.add_argument("--crop", help="also score this crop's anchors and the regions")
    parser.add_argument(
        "--wind-height-m",
        type=float,
        help="the wind's measurement height (default: climate_variables.yaml's)",
    )
    args = parser.parse_args(argv)
    missing = [n for n in input_filenames() if not (data_dir / n).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} WorldClim input files missing from {data_dir}, e.g. {missing[0]}.\n"
            "Run: python scripts/ingest/download_worldclim.py"
        )
    height = wind_height_m(args.wind_height_m)
    print(
        "Hargreaves vs FAO-56 Penman-Monteith (wind read as measured at "
        f"{height:g} m), WorldClim 2.1 normals 1970-2000 (10m)"
    )
    for name in args.regions:
        print("\n".join(compare_region(name, data_dir, height)))
    if args.crop:
        print("\n".join(compare_crop(args.crop, args.regions, data_dir, height)))


if __name__ == "__main__":
    main()
