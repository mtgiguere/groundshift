"""GET /api/v1/crops and /api/v1/crops/{crop_id}: the crop profiles in crop_profiles/.

Profiles are read as plain YAML on each request, without the checks
load_profile_from_yaml makes. The detail returns the profile's `thresholds`
block only: its seasons (growing_season, winter_season, gaez_seasons), water
balance and agro-climatic constraints are left out. For maize, wheat and cacao,
scored on GAEZ seasons, that leaves annual rainfall (and wheat's frost index).
"""

import math
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, field_validator


class ClimateThreshold(BaseModel):
    """Trapezoid bounds; null where the profile leaves a side open (-.inf/.inf)."""

    viable_min: float | None
    optimal_min: float | None
    optimal_max: float | None
    viable_max: float | None

    @field_validator("*", mode="after")
    @classmethod
    def _open_bound_is_null(cls, value: float | None) -> float | None:
        return value if value is None or math.isfinite(value) else None


class ClimateEnvelope(BaseModel):
    """A profile's thresholds by variable name; the name ends in its unit (e.g. _c, _mm)."""

    thresholds: dict[str, ClimateThreshold]


class CropSummary(BaseModel):
    """A crop's id (the profile's crop_id), display name and scientific name."""

    id: str
    name: str
    scientific_name: str | None = None


class CropDetail(BaseModel):
    """A crop and its thresholds; its seasons, water balance and agro-climatic constraints
    are not included."""

    id: str
    name: str
    scientific_name: str | None = None
    climate_envelope: ClimateEnvelope


class CropListResponse(BaseModel):
    """Every profile, sorted by file name, and how many."""

    crops: list[CropSummary]
    total: int


def make_crops_router(profiles_dir: Path) -> APIRouter:
    """The crop routes, reading profiles from `profiles_dir`; an unknown crop is a 404."""
    router = APIRouter()

    def _load_yaml(path: Path) -> dict:
        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f)

    @router.get("/crops", response_model=CropListResponse)
    def list_crops():
        crops = []
        for path in sorted(profiles_dir.glob("*.yaml")):
            data = _load_yaml(path)
            crops.append(
                CropSummary(
                    id=data["crop_id"],
                    name=data["name"],
                    scientific_name=data.get("scientific_name"),
                )
            )
        return CropListResponse(crops=crops, total=len(crops))

    @router.get("/crops/{crop_id}", response_model=CropDetail)
    def get_crop(crop_id: str):
        path = profiles_dir / f"{crop_id}.yaml"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Crop '{crop_id}' not found.")
        data = _load_yaml(path)
        return CropDetail(
            id=data["crop_id"],
            name=data["name"],
            scientific_name=data.get("scientific_name"),
            climate_envelope=ClimateEnvelope(
                thresholds={
                    var: ClimateThreshold(**bounds)
                    for var, bounds in data["climate_envelope"]["thresholds"].items()
                }
            ),
        )

    return router
