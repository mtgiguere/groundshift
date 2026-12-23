"""The period a run is for."""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class TimeRange:
    """A run's period; a projection's also names its scenario and horizon year.

    scenario (e.g. "ssp245") and horizon_year (the end year of a WorldClim
    20-year period, e.g. 2040 for 2021-2040) are None for the baseline. Raises
    ValueError if end is before start.
    """

    start: datetime
    end: datetime
    scenario: str | None = None
    horizon_year: int | None = None

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must not be before start ({self.start})")
