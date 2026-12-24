"""GET /api/v1/crops/{crop_id}/transitions: the other crops, ranked by how far their
climate limits overlap the crop's.

The ranking is TransitionRecommender's (core/opportunity/transition_recommender.py)
on the profiles as written in crop_profiles/, read as plain YAML: not adjusted
for a water regime. It compares only each profile's `thresholds` block, so
maize, wheat and cacao, scored on GAEZ seasons, are compared on their annual
rainfall limits (and wheat's frost index) alone. The CLI's prescribe ranks
alternatives differently, by each crop's projected suitability where the crop
is losing (core/opportunity/alternatives.py); this endpoint has no region or
climate to score them on.
"""

from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from groundshift.core.opportunity.transition_recommender import TransitionRecommender


class TransitionSuggestionResponse(BaseModel):
    """A candidate crop and its overlap with the crop's limits: 0 (none) to 1 (the same),
    rounded to four places."""

    crop_id: str
    crop_name: str
    overlap_score: float


class TransitionsResponse(BaseModel):
    """Every other crop, highest overlap first."""

    crop_id: str
    suggestions: list[TransitionSuggestionResponse]


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_transitions_router(profiles_dir: Path) -> APIRouter:
    """The route, reading profiles from `profiles_dir`; an unknown crop is a 404."""
    router = APIRouter()

    @router.get("/crops/{crop_id}/transitions", response_model=TransitionsResponse)
    def get_transitions(crop_id: str):
        profile_path = profiles_dir / f"{crop_id}.yaml"
        if not profile_path.exists():
            raise HTTPException(status_code=404, detail=f"Crop '{crop_id}' not found.")

        current = _load_yaml(profile_path)
        candidates = [
            _load_yaml(p) for p in sorted(profiles_dir.glob("*.yaml")) if p.stem != crop_id
        ]

        result = TransitionRecommender(candidates).recommend(current)
        return TransitionsResponse(
            crop_id=crop_id,
            suggestions=[
                TransitionSuggestionResponse(
                    crop_id=s.crop_id,
                    crop_name=s.crop_name,
                    overlap_score=round(s.overlap_score, 4),
                )
                for s in result.suggestions
            ],
        )

    return router
