"""Compare Landsat's sensors where they overlap, on the download's kept scenes.

TM (Landsat 4 and 5), ETM+ (Landsat 7) and OLI (Landsat 8 and 9) read NDVI
differently (groundshift/core/imagery/landsat_sensors.py says how, and how the
Landsat download puts them on one scale). This script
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
from datetime import datetime
from pathlib import Path

import numpy as np

from groundshift.core.imagery.landsat_sensors import PAIRS, ROY_2016, fit, paired

_DATA_DIR = Path(__file__).parents[1] / "data" / "landsat"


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
