"""Alternative crops (core/opportunity/transition_recommender.py)."""

from dataclasses import dataclass


@dataclass
class TransitionSuggestion:
    """A candidate crop and the overlap of its thresholds with the crop's, 0 to 1."""

    crop_id: str
    crop_name: str
    overlap_score: float


@dataclass
class TransitionResult:
    """The candidates, highest overlap first."""

    suggestions: list[TransitionSuggestion]
