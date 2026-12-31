"""One thing people on the ground saw: where, over which years, and how they know."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from groundshift.models.bounding_box import BoundingBox


@dataclass(frozen=True)
class FieldObservation:
    """A record from field_observations/ (core/observations/field_observations.py
    reads and checks them).

    region is the folder it sits in, and contributor and licence its file's. local
    is True for a file under field_observations/local/, which is never committed.
    years are the first and last years the change was seen over. crop is the crop
    the record is about (None for vegetation alone), to what it was switched to.
    """

    id: str
    region: str
    contributor: str
    licence: str
    file: Path
    local: bool
    area: BoundingBox
    years: tuple[int, int]
    seen: str
    how_known: str
    recorded: date
    source: str
    cause: tuple[str, ...] = ("unknown",)
    crop: str | None = None
    to: str | None = None
    place: str = ""
    extent: str = ""
