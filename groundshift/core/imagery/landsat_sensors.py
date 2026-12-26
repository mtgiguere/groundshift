"""Landsat's sensors compared where they overlap, and put on one scale.

TM (Landsat 4 and 5), ETM+ (Landsat 7) and OLI (Landsat 8 and 9) read NDVI
differently: their bands differ (Roy et al. 2016, Remote Sensing of Environment
185:57-70), and Collection 2 corrects the atmosphere with LEDAPS for TM and ETM+
and LaSRC for OLI. A trend from 1985 crosses those changes, so the Landsat
download puts every scene's NDVI on the scale of the newest sensor in the run,
chained TM to ETM+ to OLI.

Sensors are compared within a month, not over a year: two sensors seldom sample a
year's seasons alike. Landsat 7 began imaging in July 1999, after Ethiopia's main
rains, and over that year its median NDVI read 0.11 above TM's on the same cells;
within a month, 0.02.

Over Ethiopia (December 2026), OLI read 0.035 above ETM+ in every year 2013-2016
(256,727 cell-months, r 0.98), about twice what Roy et al.'s transform predicts;
TM read within 0.01 of ETM+ in 2000-2008, 0.034 below it by 2011.
scripts/check_landsat_sensors.py reports these for any region.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SENSOR = {
    "landsat-4": "TM",
    "landsat-5": "TM",
    "landsat-7": "ETM+",
    "landsat-8": "OLI",
    "landsat-9": "OLI",
}
ORDER = ("TM", "ETM+", "OLI")
PAIRS = (("TM", "ETM+"), ("ETM+", "OLI"))

# Roy et al. (2016) Table 3, surface NDVI, ETM+ to OLI, NDVI 0-1, 28,056,271 pixel
# pairs over the conterminous US, 2013-2014, both sensors corrected by LEDAPS
# (read in the NIH author manuscript, PMC6999663). They give none for TM.
ROY_2016 = {"ols": (0.0235, 0.9723), "rma": (0.0149, 1.0035)}


def scene_month(scene_id: str) -> int:
    """The month a Landsat Collection 2 scene was taken, from its id
    (e.g. LC08_L2SP_168055_20231229_20240108_02_T1). Raises ValueError for an id
    without one."""
    parts = scene_id.split("_")
    if len(parts) < 4 or not parts[3][4:6].isdigit():
        raise ValueError(f"{scene_id!r} is not a Landsat Collection 2 scene id with a date")
    return int(parts[3][4:6])


def record_sensors(kept: Mapping[str, np.ndarray]) -> np.ndarray:
    """The sensor (TM, ETM+ or OLI) of each kept record."""
    by_scene = np.array([SENSOR.get(p, p) for p in kept["platforms"]], dtype=object)
    return by_scene[kept["scene"]] if by_scene.size else by_scene


def record_ndvi(kept: Mapping[str, np.ndarray]) -> np.ndarray:
    """Each kept record's NDVI, (nir - red) / (nir + red)."""
    red, nir = kept["red"].astype(float), kept["nir"].astype(float)
    return (nir - red) / (nir + red)


def _medians(kept: Mapping[str, np.ndarray], sensor: str) -> pd.DataFrame:
    """Each cell's median NDVI over the sensor's scenes in each month, and how many
    scenes, indexed by (cell, month)."""
    months = np.array([scene_month(s) for s in kept["scene_ids"]], dtype=int)[kept["scene"]]
    mine = record_sensors(kept) == sensor
    ndvi = pd.Series(record_ndvi(kept)[mine])
    grouped = ndvi.groupby([kept["cells"][mine], months[mine]])
    return pd.DataFrame({"median": grouped.median(), "scenes": grouped.size()})


def paired(
    kept: Mapping[str, np.ndarray], first: str, second: str, min_scenes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """The two sensors' median NDVI in each cell and month both saw in at least
    min_scenes scenes, where both medians lie in 0-1 (the range Roy et al. fitted).
    A sensor revisits a cell every 16 days, so about twice a month: 2 asks that each
    month's median be at least a pair."""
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


@dataclass(frozen=True)
class Harmonization:
    """How each sensor's NDVI is put on one scale: scale is the sensor every NDVI
    reads as (None: as delivered), lines maps a sensor to (intercept, slope) onto
    that scale, and method says it in words for the file's tags."""

    scale: str | None
    method: str
    lines: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def apply(self, ndvi: np.ndarray, sensors: np.ndarray) -> np.ndarray:
        """ndvi with each sensor's line applied, clipped to -1..1 (a line fitted on
        0-1 can carry a value just past either end)."""
        out = np.asarray(ndvi, dtype=float).copy()
        for sensor, (a, b) in self.lines.items():
            mine = sensors == sensor
            out[mine] = np.clip(a + b * out[mine], -1.0, 1.0)
        return out


def _newest(present: set[str]) -> str:
    return max(present, key=ORDER.index)


def as_delivered() -> Harmonization:
    """Every sensor's NDVI as Collection 2 delivers it."""
    return Harmonization(None, "TM, ETM+ and OLI as delivered: not harmonized")


def roy_2016(present: set[str]) -> Harmonization:
    """Roy et al.'s least-squares ETM+ to OLI line, for ETM+ and for TM taken as
    ETM+ (they give none for TM), when OLI is in the run; else nothing to change."""
    scale = _newest(present)
    a, b = ROY_2016["ols"]
    if scale != "OLI":
        return Harmonization(scale, f"on {scale}'s scale: TM taken as ETM+ (Roy et al. 2016)")
    lines = {sensor: (a, b) for sensor in ("TM", "ETM+") if sensor in present}
    return Harmonization(
        "OLI",
        f"on OLI's scale: ETM+ to OLI {a:+.4f} + {b:.4f} x, TM taken as ETM+ (Roy et al. 2016, "
        "Table 3, least squares; conterminous US 2013-2014, LEDAPS for both sensors)",
        lines,
    )


def fit_region(
    kept_years: Iterable[Mapping[str, np.ndarray]],
    present: set[str],
    *,
    min_pairs: int = 1000,
    min_scenes: int = 2,
) -> Harmonization:
    """Each sensor put on the newest present sensor's scale by least-squares lines
    fitted on this region's own overlap: each sensor's median NDVI in every cell and
    month both saw (paired). Raises ValueError where a needed pair of sensors has
    fewer than min_pairs cell-months, naming the other choices."""
    scale = _newest(present)
    steps = [
        (first, second)
        for first, second in PAIRS
        if ORDER.index(second) <= ORDER.index(scale)
        and ORDER.index(first) >= min(ORDER.index(s) for s in present)
    ]
    xs = {pair: [] for pair in steps}
    ys = {pair: [] for pair in steps}
    for kept in kept_years if steps else ():
        for pair in steps:
            x, y = paired(kept, *pair, min_scenes=min_scenes)
            xs[pair].append(x)
            ys[pair].append(y)
    fits = {}
    for pair in steps:
        x = np.concatenate(xs[pair]) if xs[pair] else np.empty(0)
        if x.size < min_pairs:
            raise ValueError(
                f"{pair[0]} and {pair[1]} both saw only {x.size} cell-months here (fewer "
                f"than {min_pairs}): too few to fit this region's own line. Choose "
                "--harmonize roy2016 (Roy et al. 2016's published line) or none."
            )
        fits[pair] = fit(x, np.concatenate(ys[pair]))
    lines, words, carried = {}, [], (0.0, 1.0)
    # Walk from the newest sensor back: each older sensor's line onto the scale is
    # its line onto the next sensor, followed by that sensor's line onto the scale.
    for first, second in reversed(steps):
        a1, b1 = fits[(first, second)]["ols"]
        a2, b2 = carried
        carried = (a2 + b2 * a1, b2 * b1)
        lines[first] = carried
        result = fits[(first, second)]
        via = f" via {second}" if second != scale else ""
        words.append(
            f"{first} to {scale}{via} {carried[0]:+.4f} + {carried[1]:.4f} x "
            f"({first} to {second} fitted on {result['n']} cell-months, r {result['r']:.3f})"
        )
    if not lines:
        return Harmonization(scale, f"{scale} only: one sensor, nothing to harmonize")
    return Harmonization(
        scale,
        f"on {scale}'s scale, by least-squares lines fitted on this region's overlap "
        "(each sensor's median NDVI in every cell and month both saw, 2+ scenes each): "
        + "; ".join(reversed(words)),
        lines,
    )
