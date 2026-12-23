"""Calibration anchors scored on a run's suitability, and alerted below their role's floor.

An anchor is a box around a known growing region (a crop profile's
`calibration_anchors`). It is judged on the box's cells, or, where the crop map
can place the crop, on the cells where it is grown, weighted by harvested area
(crop_area.py); and within a cited elevation band where it has one.
origin_center anchors alert below 0.70 and production_reference anchors below
0.60 (docs/ARCHITECTURE.md, "Calibration Anchor Monitoring"); stress_reference
anchors have no floor and never alert. An alert is reported; it does not stop
the run.
"""

import numpy as np
import xarray as xr

from groundshift.core.calibration.crop_area import (
    SUBNATIONAL_QUALITY,
    CropArea,
    census_label,
)
from groundshift.core.grid import require_same_grid
from groundshift.models.anchor_score import AnchorScore
from groundshift.models.calibration_anchor import CalibrationAnchor
from groundshift.models.suitability_result import SuitabilityResult

# Minimum acceptable score by role. stress_reference has no floor — a
# declining score there confirms the model is working, not a problem.
_EXPECTED_MIN: dict[str, float | None] = {
    "origin_center": 0.70,
    "production_reference": 0.60,
    "stress_reference": None,
}


_NOT_CHECKED = {
    "irrigated": "irrigated anchor: checked with --water irrigated",
    "rainfed": "rain-fed anchor: checked in rain-fed runs",
}


def _judged_cells(
    score, confidence, area: CropArea, box, where: str = "box"
) -> tuple[float, float, str]:
    """Score and confidence weighted by harvested area, or the whole box (or
    band) and why."""
    hectares = area.hectares.sel(x=box["x"], y=box["y"]).values
    quality = area.quality.sel(x=box["x"], y=box["y"]).values
    scored = np.isfinite(score) & (hectares > 0)
    total = float(hectares[scored].sum())
    whole = float(np.nanmean(score)), float(np.nanmean(confidence))
    if total <= 0:
        return (*whole, f"whole {where}: the crop map records no {area.crop} here")
    census = float((hectares[scored] * quality[scored]).sum() / total)
    if census < SUBNATIONAL_QUALITY:
        return (
            *whole,
            f"whole {where}: the crop map has only national statistics for {area.crop} here, "
            f"so it cannot place the crop within the {where}",
        )
    w = hectares[scored]
    return (
        float((score[scored] * w).sum() / total),
        float((confidence[scored] * w).sum() / total),
        f"weighted by {total / 1000:.1f} thousand ha of {area.crop} "
        f"(census mostly {census_label(census)})",
    )


def _within_band(
    anchor: CalibrationAnchor,
    score: xr.DataArray,
    confidence: xr.DataArray,
    elevation: xr.DataArray | None,
) -> tuple[xr.DataArray, xr.DataArray, str]:
    """The anchor's cells within its elevation band (inclusive; unknown
    elevation is left out), and a line saying so."""
    if anchor.elevation_m is None or score.size == 0:
        return score, confidence, ""
    if elevation is None:
        raise ValueError(
            f"Anchor '{anchor.anchor_id}' is judged within an elevation band: "
            "pass the elevation on the score grid."
        )
    clipped = elevation.sel(x=slice(*_lon(anchor)), y=slice(*_lat(anchor)))
    require_same_grid(
        score, clipped, what=f"Anchor '{anchor.anchor_id}': the score and the elevation"
    )
    low, high = anchor.elevation_m
    inside = (clipped >= low) & (clipped <= high)
    cells = int((inside & score.notnull()).sum())
    if cells == 0:
        return (
            score.where(inside),
            confidence.where(inside),
            (f"no cells at {low:g}-{high:g} m in the box"),
        )
    return (
        score.where(inside),
        confidence.where(inside),
        f"cells at {low:g}-{high:g} m only ({cells} cells)",
    )


def _lon(anchor: CalibrationAnchor) -> tuple[float, float]:
    return anchor.region.min_lon, anchor.region.max_lon


def _lat(anchor: CalibrationAnchor) -> tuple[float, float]:
    # y is descending in rasters (N to S), so the slice runs max to min.
    return anchor.region.max_lat, anchor.region.min_lat


def score_anchors(
    result: SuitabilityResult,
    anchors: list[CalibrationAnchor],
    water_regime: str = "rainfed",
    crop_area: CropArea | None = None,
    elevation: xr.DataArray | None = None,
) -> list[AnchorScore]:
    """Clip the suitability surface to each anchor region and return mean scores.

    Uses x (lon) and y (lat) coordinate names as produced by rioxarray.
    y coordinates are typically descending in rasters (N→S), so the slice
    is written max_lat→min_lat. On a grid with y ascending it selects no
    cells, and the anchor's score is NaN.

    An anchor is judged only in runs of its own water regime: an irrigated
    production zone says nothing about rain-fed suitability, and the reverse.

    With a crop map, an anchor is judged on the cells where its crop is grown,
    weighted by harvested area, where the map's census can place the crop;
    otherwise on the whole box, and the result says which and why.

    An anchor with an elevation band (a published range, e.g. where a crop
    was surveyed) is judged only on cells within it, which needs `elevation`
    on the score's grid; with a crop map too, the band is weighted by area.
    """
    scores = []
    for anchor in anchors:
        clipped_score = result.score.sel(x=slice(*_lon(anchor)), y=slice(*_lat(anchor)))
        clipped_conf = result.confidence.sel(x=slice(*_lon(anchor)), y=slice(*_lat(anchor)))
        clipped_score, clipped_conf, band = _within_band(
            anchor, clipped_score, clipped_conf, elevation
        )

        mean_score = float(clipped_score.mean(skipna=True))
        mean_conf = float(clipped_conf.mean(skipna=True))
        basis = ""
        if crop_area is not None and np.isfinite(clipped_score.values).any():
            box = {"x": clipped_score.x, "y": clipped_score.y}
            mean_score, mean_conf, basis = _judged_cells(
                clipped_score.values,
                clipped_conf.values,
                crop_area,
                box,
                where="band" if band else "box",
            )
        basis = "; ".join(part for part in (band, basis) if part)

        expected_min = _EXPECTED_MIN[anchor.role]
        not_checked = ""
        if anchor.water != water_regime:
            expected_min = None
            not_checked = _NOT_CHECKED[anchor.water]
        alert = expected_min is not None and mean_score < expected_min

        scores.append(
            AnchorScore(
                anchor=anchor,
                score=mean_score,
                confidence=mean_conf,
                expected_min=expected_min,
                alert_triggered=alert,
                not_checked=not_checked,
                basis=basis,
            )
        )
    return scores
