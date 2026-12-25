"""Compare Landsat's sensors where they overlap, on the download's kept scenes.

TM (Landsat 4 and 5), ETM+ (Landsat 7) and OLI (Landsat 8 and 9) read NDVI
differently: their bands differ (Roy et al. 2016, Remote Sensing of Environment
185:57-70), and Collection 2 corrects the atmosphere with LEDAPS for TM and ETM+
and LaSRC for OLI. A trend over 1985 onwards crosses those changes. This script
reads the scenes scripts/ingest/download_landsat.py keeps (data/landsat/years/),
and, in each month two sensors both saw a cell, takes each sensor's median NDVI
there (the month from each scene's id). It fits the second on the first
(ordinary least squares, and reduced major axis, which allows for error in both)
over those cell-months, reports the mean difference year by year, and sets Roy
et al.'s ETM+ to OLI surface NDVI transform (Table 3) beside it.

Within a month, not over the year: two sensors seldom sample a year's seasons
alike. Landsat 7 began imaging in July 1999, after Ethiopia's main rains, and
over that year its median NDVI read 0.11 above TM's on the same cells; within a
month, 0.02.

Usage:
    python -m scripts.check_landsat_sensors ethiopia
"""

import argparse
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SENSOR = {
    "landsat-4": "TM",
    "landsat-5": "TM",
    "landsat-7": "ETM+",
    "landsat-8": "OLI",
    "landsat-9": "OLI",
}
PAIRS = (("TM", "ETM+"), ("ETM+", "OLI"))

# Roy et al. (2016) Table 3, surface NDVI, ETM+ to OLI, NDVI 0-1, 28,056,271 pixel
# pairs over the conterminous US, 2013-2014, both sensors corrected by LEDAPS
# (read in the NIH author manuscript, PMC6999663).
ROY_2016 = {"ols": (0.0235, 0.9723), "rma": (0.0149, 1.0035)}

_DATA_DIR = Path(__file__).parents[1] / "data" / "landsat"


def _month(scene_id: str) -> int:
    """The month a Landsat Collection 2 scene was taken, from its id
    (e.g. LC08_L2SP_168055_20231229_20240108_02_T1)."""
    return int(scene_id.split("_")[3][4:6])


def _medians(kept: Mapping[str, np.ndarray], sensor: str) -> pd.DataFrame:
    """Each cell's median NDVI over the sensor's scenes in each month, and how many
    scenes, indexed by (cell, month)."""
    red, nir = kept["red"].astype(float), kept["nir"].astype(float)
    sensors = np.array([SENSOR.get(p, p) for p in kept["platforms"][kept["scene"]]])
    months = np.array([_month(s) for s in kept["scene_ids"]])[kept["scene"]]
    mine = sensors == sensor
    ndvi = pd.Series(((nir - red) / (nir + red))[mine])
    grouped = ndvi.groupby([kept["cells"][mine], months[mine]])
    return pd.DataFrame({"median": grouped.median(), "scenes": grouped.size()})


def paired(
    kept: Mapping[str, np.ndarray], first: str, second: str, min_scenes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """The two sensors' median NDVI in each cell and month both saw in at least
    min_scenes scenes, where both medians lie in 0-1 (the range Roy et al. fitted)."""
    a, b = _medians(kept, first), _medians(kept, second)
    both = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    keep = (
        (both["scenes_a"] >= min_scenes)
        & (both["scenes_b"] >= min_scenes)
        & both["median_a"].between(0, 1)
        & both["median_b"].between(0, 1)
    )
    return both.loc[keep, "median_a"].to_numpy(), both.loc[keep, "median_b"].to_numpy()


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    """y on x: ordinary least squares and reduced major axis, as (intercept, slope),
    with Pearson's r and the number of points."""
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(), y.std()
    r = float(((x - mx) * (y - my)).mean() / (sx * sy))
    ols = r * sy / sx
    rma = np.sign(r) * sy / sx
    return {
        "ols": (float(my - ols * mx), float(ols)),
        "rma": (float(my - rma * mx), float(rma)),
        "r": r,
        "n": int(x.size),
    }


def _line(name, coefficients, first, second):
    a, b = coefficients
    at = "  ".join(f"{v:.1f}: {a + b * v:.3f}" for v in (0.2, 0.4, 0.6))
    print(f"    {name:26s} {second} = {a:+.4f} + {b:.4f} {first}   ({at})")


def check(region: str, data_dir: Path, min_scenes: int) -> None:
    files = sorted((data_dir / "years").glob(f"landsat_scenes_{region}_*.npz"))
    if not files:
        raise SystemExit(
            f"No kept scenes for {region} in {data_dir / 'years'}: run "
            f"python scripts/ingest/download_landsat.py --region {region}"
        )
    print(f"Checked {datetime.now():%Y-%m-%d}: {len(files)} years of {region}'s kept scenes")
    for first, second in PAIRS:
        xs, ys = [], []
        print(f"\n{first} and {second}, cell-months both saw in {min_scenes}+ scenes:")
        for path in files:
            with np.load(path) as kept:
                x, y = paired({k: kept[k] for k in kept.files}, first, second, min_scenes)
            if x.size:
                year = path.stem.rsplit("_", 1)[1]
                d = y - x
                print(
                    f"  {year}: {x.size:5d} cell-months, {second} - {first} mean {d.mean():+.4f}, "
                    f"median {np.median(d):+.4f}"
                )
                xs.append(x)
                ys.append(y)
        if not xs:
            print("  no year where both saw a cell often enough")
            continue
        result = fit(np.concatenate(xs), np.concatenate(ys))
        print(f"  all years: {result['n']} cell-months, r {result['r']:.3f}")
        _line("least squares", result["ols"], first, second)
        _line("reduced major axis", result["rma"], first, second)
        if (first, second) == ("ETM+", "OLI"):
            _line("Roy 2016 least squares", ROY_2016["ols"], first, second)
            _line("Roy 2016 reduced major axis", ROY_2016["rma"], first, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("region")
    parser.add_argument("--data-dir", type=Path, default=_DATA_DIR)
    parser.add_argument(
        "--min-scenes",
        type=int,
        default=2,
        # A sensor revisits a cell every 16 days, so about twice a month (more where
        # paths overlap): 2 asks that each month's median be at least a pair.
        help="scenes each sensor must have of a cell in a month (default 2)",
    )
    args = parser.parse_args()
    check(args.region, args.data_dir, args.min_scenes)
