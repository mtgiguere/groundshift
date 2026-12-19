import numpy as np

from groundshift.core.calibration.crop_area import (
    SUBNATIONAL_QUALITY,
    CropArea,
    census_label,
)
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


def _judged_cells(score, confidence, area: CropArea, box) -> tuple[float, float, str]:
    """Score and confidence weighted by harvested area, or the whole box and why."""
    hectares = area.hectares.sel(x=box["x"], y=box["y"]).values
    quality = area.quality.sel(x=box["x"], y=box["y"]).values
    scored = np.isfinite(score) & (hectares > 0)
    total = float(hectares[scored].sum())
    whole = float(np.nanmean(score)), float(np.nanmean(confidence))
    if total <= 0:
        return (*whole, f"whole box: the crop map records no {area.crop} here")
    census = float((hectares[scored] * quality[scored]).sum() / total)
    if census < SUBNATIONAL_QUALITY:
        return (
            *whole,
            f"whole box: the crop map has only national statistics for {area.crop} here, "
            "so it cannot place the crop within the box",
        )
    w = hectares[scored]
    return (
        float((score[scored] * w).sum() / total),
        float((confidence[scored] * w).sum() / total),
        f"weighted by {total / 1000:.1f} thousand ha of {area.crop} "
        f"(census mostly {census_label(census)})",
    )


def score_anchors(
    result: SuitabilityResult,
    anchors: list[CalibrationAnchor],
    water_regime: str = "rainfed",
    crop_area: CropArea | None = None,
) -> list[AnchorScore]:
    """Clip the suitability surface to each anchor region and return mean scores.

    Uses x (lon) and y (lat) coordinate names as produced by rioxarray.
    y coordinates are typically descending in rasters (N→S), so the slice
    is written max_lat→min_lat to select correctly on either orientation.

    An anchor is judged only in runs of its own water regime: an irrigated
    production zone says nothing about rain-fed suitability, and the reverse.

    With a crop map, an anchor is judged on the cells where its crop is grown,
    weighted by harvested area, where the map's census can place the crop;
    otherwise on the whole box, and the result says which and why.
    """
    scores = []
    for anchor in anchors:
        bb = anchor.region

        clipped_score = result.score.sel(
            x=slice(bb.min_lon, bb.max_lon),
            y=slice(bb.max_lat, bb.min_lat),
        )
        clipped_conf = result.confidence.sel(
            x=slice(bb.min_lon, bb.max_lon),
            y=slice(bb.max_lat, bb.min_lat),
        )

        mean_score = float(clipped_score.mean(skipna=True))
        mean_conf = float(clipped_conf.mean(skipna=True))
        basis = ""
        if crop_area is not None and np.isfinite(clipped_score.values).any():
            box = {"x": clipped_score.x, "y": clipped_score.y}
            mean_score, mean_conf, basis = _judged_cells(
                clipped_score.values, clipped_conf.values, crop_area, box
            )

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
