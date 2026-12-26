"""GET /api/v1/crops/{crop_id}/emerging: opportunity zones precomputed by
scripts/export_emerging.py.

Reads every data/results/emerging/{crop_id}_*.json that the file's own crop_id
says is the crop's, on each request; no pipeline runs. Each zone carries what
the file it came from records: the climate dataset and models, the baseline,
the water regime, the caveats and the trend rule that judged its confidence,
with what its cells showed of the Landsat trend. A file from before the
baseline, water regime, caveats or trend rule were recorded says so.
"""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


class ZoneTrendOut(BaseModel):
    """What a zone's cells showed of the Landsat trend: the median trend (NDVI a
    year), the size rule's floor and the significance test's p, each None where not
    had (core/opportunity/trend_rules.py)."""

    slope: float | None
    floor: float | None
    p: float | None


class EmergingZone(BaseModel):
    """One region's opportunity zone for one scenario and period: its size in cells and
    its confidence (low: the projections alone; medium: the Landsat trend in its cells
    agrees by the trend rule; core/opportunity/zone_confidence.py), with what its cells
    showed (None without the Landsat trend)."""

    region: str
    scenario: str
    horizon_year: int
    period: str
    cell_count: int
    confidence: str
    # Provenance, per zone: zones are pooled from result files that may have
    # been computed with different climate models.
    climate_dataset: str
    climate_models: list[str]
    baseline: str
    water: str
    caveats: list[str]
    trend_rule: str
    trend: ZoneTrendOut | None = None


class EmergingResponse(BaseModel):
    """A crop's opportunity zones, from every region with results or the one asked for."""

    crop_id: str
    emerging_zones: list[EmergingZone]


_NOT_RECORDED = "not recorded: re-run scripts/export_emerging.py"


def _load_result_files(results_dir: Path, crop_id: str) -> list[dict]:
    """The crop's files: wine_*.json also matches wine_grape's, so each file's own
    crop_id decides."""
    if not results_dir.exists():
        return []
    files = [json.loads(p.read_text()) for p in sorted(results_dir.glob(f"{crop_id}_*.json"))]
    return [f for f in files if f.get("crop_id") == crop_id]


def _recorded(result_file: dict) -> dict:
    """The baseline, water regime, caveats and trend rule the file records, each said
    to be not recorded when the file predates it: no caveats recorded is not no
    caveats."""
    rule = result_file.get("trend_rule")
    if rule and result_file.get("trend_alpha") is not None:
        rule = f"{rule}, alpha {result_file['trend_alpha']:g}"
    return {
        "trend_rule": rule or f"Trend rule {_NOT_RECORDED}",
        "baseline": result_file.get("baseline") or f"Baseline {_NOT_RECORDED}",
        "water": result_file.get("water") or f"Water regime {_NOT_RECORDED}",
        "caveats": result_file["caveats"]
        if "caveats" in result_file
        else [f"Caveats {_NOT_RECORDED}"],
    }


def make_emerging_router(results_dir: Path) -> APIRouter:
    """The route, reading `results_dir`; a 404 when the crop, or the region asked for, has
    no results."""
    router = APIRouter()

    @router.get("/crops/{crop_id}/emerging", response_model=EmergingResponse)
    def get_emerging(crop_id: str, region: str | None = None):
        result_files = _load_result_files(results_dir, crop_id)
        if not result_files:
            raise HTTPException(
                status_code=404, detail=f"No emerging-zone results for '{crop_id}'."
            )

        zones = [
            EmergingZone(
                region=f["region"],
                climate_dataset=f["climate"]["dataset"],
                climate_models=f["climate"]["models"],
                **_recorded(f),
                **z,
            )
            for f in result_files
            for z in f["zones"]
        ]

        if region is not None:
            zones = [z for z in zones if z.region == region]
            if not zones:
                raise HTTPException(
                    status_code=404,
                    detail=f"No emerging-zone results for '{crop_id}' in region '{region}'.",
                )

        return EmergingResponse(crop_id=crop_id, emerging_zones=zones)

    return router
