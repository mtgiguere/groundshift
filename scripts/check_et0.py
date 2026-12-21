"""Check Hargreaves ET0 against FAO-56 Penman-Monteith, as FAO-56 asks.

Groundshift counts dry months on Hargreaves ET0 (FAO-56 Eq. 52), which needs
only temperature, so baselines and projections share one method. FAO-56
(Allen et al. 1998) recommends Penman-Monteith (Eq. 6) and asks that
Hargreaves be checked against it in each new region. This script does that on
WorldClim 2.1's 1970-2000 normals, the only WorldClim period with radiation,
wind and vapour pressure, and reports what the difference does to the
dry-month count and, with --crop, to a crop's anchors.

Inputs, WorldClim 2.1 at 10 arc-minutes, 1970-2000: tmin, tmax, prec and elev
(from scripts/ingest/download_worldclim.py) and srad (kJ m-2 day-1), wind
(m s-1) and vapr (kPa), which --download fetches. WorldClim's download page
gives wind speed without a measurement height, so the check reads it both as
2 m and as 10 m (converted to 2 m by FAO-56 Eq. 47).

Usage:
    python -m scripts.check_et0 --download
    python -m scripts.check_et0 ethiopia colombia central_america
    python -m scripts.check_et0 ethiopia --crop coffee
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import rioxarray
import xarray as xr
import yaml

from groundshift.core.envelope.calculators import DEFAULT_SETTINGS_PATH, load_calculators
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.water_balance import (
    _DAYS_IN_MONTH,
    MID_MONTH_DAY,
    dry_months,
    extraterrestrial_radiation,
    monthly_et0,
)
from groundshift.core.envelope.worldclim_monthly_provider import WorldClimNormalsProvider
from groundshift.core.envelope.worldclim_source import WorldClimElevationSource
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange
from groundshift.regions.resolver import resolve_region
from scripts.ingest.download_worldclim import DATA_DIR, _download_and_extract, _monthly_url

_VARIABLES = ("srad", "wind", "vapr")
_WIND_HEIGHTS_M = (2.0, 10.0)
_PROFILES_DIR = Path(__file__).parents[1] / "crop_profiles"
_PERIOD = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))
_STEFAN_BOLTZMANN = 4.903e-9  # MJ K-4 m-2 day-1 (FAO-56)


def _saturation_vapour_pressure(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))  # FAO-56 Eq. 11, kPa


def psychrometric_constant(elevation_m):
    """FAO-56 Eqs. 7 and 8, kPa °C-1."""
    pressure = 101.3 * ((293 - 0.0065 * elevation_m) / 293) ** 5.26
    return 0.665e-3 * pressure


def wind_at_2m(speed, height_m):
    """Wind speed measured at height_m, converted to 2 m (FAO-56 Eq. 47).

    Eq. 47 at 2 m itself gives a factor of 1.0002, not 1: a 2 m reading is
    returned as it is."""
    if height_m == 2:
        return speed
    return speed * 4.87 / np.log(67.8 * height_m - 5.42)


def soil_heat_flux(tmean: xr.DataArray) -> xr.DataArray:
    """Monthly soil heat flux, MJ m-2 day-1, from the months either side
    (FAO-56 Eq. 43); a climatology's year wraps around."""
    after = tmean.roll(month=-1, roll_coords=False)
    before = tmean.roll(month=1, roll_coords=False)
    return 0.07 * (after - before)


def clear_sky_radiation(ra, elevation_m):
    """Clear-sky solar radiation, MJ m-2 day-1 (FAO-56 Eq. 37)."""
    return (0.75 + 2e-5 * elevation_m) * ra


def penman_monteith_et0(tmin, tmax, rs, u2, ea, elevation_m, ra, g):
    """Reference evapotranspiration, mm/day (FAO-56 Eq. 6).

    Radiation in MJ m-2 day-1, ea in kPa, u2 in m/s at 2 m. Net radiation
    follows Eqs. 37-40; where the sun never rises the clear-sky ratio is
    undefined and so is the result (NaN).
    """
    tmean = (tmin + tmax) / 2
    es = (_saturation_vapour_pressure(tmax) + _saturation_vapour_pressure(tmin)) / 2  # Eq. 12
    delta = 4098 * _saturation_vapour_pressure(tmean) / (tmean + 237.3) ** 2  # Eq. 13
    gamma = psychrometric_constant(elevation_m)
    rso = clear_sky_radiation(ra, elevation_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        cloudiness = np.minimum(rs / rso, 1.0)
    rns = (1 - 0.23) * rs  # Eq. 38
    t4 = ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
    rnl = _STEFAN_BOLTZMANN * t4 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * cloudiness - 0.35)  # 39
    rn = rns - rnl  # Eq. 40
    radiation = 0.408 * delta * (rn - g)
    aerodynamic = gamma * 900 / (tmean + 273) * u2 * (es - ea)
    return (radiation + aerodynamic) / (delta + gamma * (1 + 0.34 * u2))


def monthly_penman_monteith(
    climate: MonthlyClimate,
    srad: xr.DataArray,
    wind: xr.DataArray,
    vapr: xr.DataArray,
    elevation: xr.DataArray,
    wind_height_m: float,
) -> xr.DataArray:
    """Monthly ET0 totals, mm, from WorldClim's units: the rate on the 15th
    (as monthly_et0 takes it) times the days in the month, floored at zero
    as Hargreaves is."""
    month = climate.tmin["month"]
    day = xr.DataArray(list(MID_MONTH_DAY), dims="month", coords={"month": month})
    days = xr.DataArray(list(_DAYS_IN_MONTH), dims="month", coords={"month": month})
    rate = penman_monteith_et0(
        tmin=climate.tmin,
        tmax=climate.tmax,
        rs=srad / 1000.0,  # kJ to MJ
        u2=wind_at_2m(wind, wind_height_m),
        ea=vapr,
        elevation_m=elevation,
        ra=extraterrestrial_radiation(climate.tmin["y"], day),
        g=soil_heat_flux(climate.tavg),
    )
    return np.maximum(rate, 0.0) * days


def input_filenames(resolution: str = "10m") -> list[str]:
    return [f"wc2.1_{resolution}_{v}_{m:02d}.tif" for v in _VARIABLES for m in range(1, 13)]


def download_inputs(dest_dir: Path = DATA_DIR, resolution: str = "10m") -> None:
    """Fetch WorldClim's monthly srad, wind and vapr (https, UC Davis), once."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for variable in _VARIABLES:
        members = [n for n in input_filenames(resolution) if f"_{variable}_" in n]
        if all((dest_dir / n).exists() for n in members):
            continue
        _download_and_extract(
            url=_monthly_url(variable, resolution), members=members, dest_dir=dest_dir
        )


def _on_grid_of(path: Path, like: xr.DataArray) -> xr.DataArray:
    with rioxarray.open_rasterio(path, masked=True) as src:
        layer = src.squeeze("band", drop=True)
        return layer.sel(y=like["y"], x=like["x"], method="nearest", tolerance=1e-6).astype(
            "float64"
        )


def _monthly_layer(data_dir: Path, variable: str, like: xr.DataArray) -> xr.DataArray:
    months = [
        _on_grid_of(data_dir / f"wc2.1_10m_{variable}_{m:02d}.tif", like) for m in range(1, 13)
    ]
    return xr.concat(months, dim="month").assign_coords(month=np.arange(1, 13))


def penman_monteith_totals(climate: MonthlyClimate, data_dir: Path, wind_height_m: float):
    like = climate.tmin.isel(month=0)
    return monthly_penman_monteith(
        climate,
        srad=_monthly_layer(data_dir, "srad", like),
        wind=_monthly_layer(data_dir, "wind", like),
        vapr=_monthly_layer(data_dir, "vapr", like),
        elevation=_on_grid_of(data_dir / "wc2.1_10m_elev.tif", like),
        wind_height_m=wind_height_m,
    )


def _fraction() -> float:
    with open(DEFAULT_SETTINGS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)["dry_months"]["fraction"]


def _label(height: float) -> str:
    return f"Penman-Monteith, wind read as {height:g} m"


def _sources(data_dir: Path) -> dict[str, MonthlyClimateSource]:
    provider = WorldClimNormalsProvider(data_dir)
    static = WorldClimElevationSource(data_dir)
    calculators = load_calculators()
    fraction = _fraction()
    sources = {"Hargreaves": MonthlyClimateSource(provider, static=static, calculators=calculators)}
    for height in _WIND_HEIGHTS_M:

        def count(climate, height=height):
            et0 = penman_monteith_totals(climate, data_dir, height)
            return dry_months(climate, fraction=fraction, et0=et0)

        dry = Calculator(count, f"months with rainfall below {fraction} × ET0; {_label(height)}")
        sources[_label(height)] = MonthlyClimateSource(
            provider, static=static, calculators={**calculators, "dry_months": dry}
        )
    return sources


def region_stats(name: str, data_dir: Path) -> list[dict]:
    """For each wind height: median annual ET0 by both methods over cells
    where both counts are known, and how the dry-month count changes."""
    climate = WorldClimNormalsProvider(data_dir).monthly(resolve_region(name))
    hargreaves = monthly_et0(climate).sum("month")
    counted = dry_months(climate, fraction=_fraction())
    stats = []
    for height in _WIND_HEIGHTS_M:
        pm = penman_monteith_totals(climate, data_dir, height)
        pm_count = dry_months(climate, fraction=_fraction(), et0=pm)
        known = counted.notnull() & pm_count.notnull()
        change = (counted - pm_count).where(known)
        stats.append(
            {
                "wind_height_m": height,
                "cells": int(known.sum()),
                "hargreaves_mm": float(hargreaves.where(known).median()),
                "penman_monteith_mm": float(pm.sum("month").where(known).median()),
                "share_changed": float((change != 0).where(known).mean()),
                "mean_change": float(change.mean()),
            }
        )
    return stats


def compare_region(name: str, data_dir: Path) -> list[str]:
    lines = [f"{name}:"]
    for s in region_stats(name, data_dir):
        h, pm = s["hargreaves_mm"], s["penman_monteith_mm"]
        lines.append(
            f"  {_label(s['wind_height_m'])}: median annual ET0 Hargreaves {h:.0f} mm, "
            f"Penman-Monteith {pm:.0f} mm (Hargreaves {h / pm - 1:+.0%}); dry-month count "
            f"differs in {s['share_changed']:.0%} of {s['cells']} cells, mean Hargreaves - PM "
            f"{s['mean_change']:+.2f} months"
        )
    return lines


def compare_crop(crop: str, regions: list[str], data_dir: Path) -> list[str]:
    profile = for_water_regime(load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml"), "rainfed")
    places = {
        f"{a['name']} (whole box)": BoundingBox(
            min_lon=a["bbox"][0], min_lat=a["bbox"][1], max_lon=a["bbox"][2], max_lat=a["bbox"][3]
        )
        for a in profile.get("calibration_anchors", [])
    }
    places.update({f"{r} (mean)": resolve_region(r) for r in regions})
    sources = _sources(data_dir)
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
    parser.add_argument("--download", action="store_true", help="fetch srad, wind and vapr")
    args = parser.parse_args(argv)
    if args.download:
        download_inputs(data_dir)
    missing = [n for n in input_filenames() if not (data_dir / n).exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} WorldClim input files missing from {data_dir}, e.g. {missing[0]}.\n"
            "Run: python -m scripts.check_et0 --download"
        )
    print("Hargreaves vs FAO-56 Penman-Monteith, WorldClim 2.1 normals 1970-2000 (10m)")
    for name in args.regions:
        print("\n".join(compare_region(name, data_dir)))
    if args.crop:
        print("\n".join(compare_crop(args.crop, args.regions, data_dir)))


if __name__ == "__main__":
    main()
