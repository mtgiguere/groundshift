"""A calibration anchor, as a crop profile declares it."""

from dataclasses import dataclass, field

from groundshift.models.bounding_box import BoundingBox

_WATER_REGIMES = ("rainfed", "irrigated")
_VALID_ROLES = frozenset({"origin_center", "production_reference", "stress_reference"})


@dataclass
class CalibrationAnchor:
    """A box around a place the crop is known to grow, its role and its water regime.

    role is origin_center, production_reference or stress_reference; each role's
    floor is in core/calibration/anchor_scorer.py. Raises ValueError for an
    unknown role or water regime, or an elevation band not running low to high.
    """

    anchor_id: str
    name: str
    role: str
    region: BoundingBox
    notes: str = field(default="")
    # "irrigated" anchors are checked only in irrigated runs, rain-fed ones
    # only in rain-fed runs (core/calibration/anchor_scorer.py; the regimes are
    # core/envelope/water.py's).
    water: str = field(default="rainfed")
    # Judged only on cells within this elevation band, metres, inclusive
    # (core/calibration/anchor_scorer.py); the profile cites where it comes from.
    elevation_m: tuple[float, float] | None = None
    elevation_source: str = field(default="")

    def __post_init__(self) -> None:
        if self.elevation_m is not None and not self.elevation_m[0] < self.elevation_m[1]:
            raise ValueError(f"elevation_m must run low to high, got {self.elevation_m}")
        if self.water not in _WATER_REGIMES:
            raise ValueError(f"water must be one of {_WATER_REGIMES}, got '{self.water}'")
        if self.role not in _VALID_ROLES:
            raise ValueError(f"role must be one of {sorted(_VALID_ROLES)}, got '{self.role}'")
