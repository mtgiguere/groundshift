"""What a zone's own cells show of the Landsat trend (core/opportunity/trend_rules.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # models name core's types without importing core
    from groundshift.core.imagery.mann_kendall import TrendTest


@dataclass(frozen=True)
class ZoneTrend:
    """The median per-cell trend on the zone's cells (NDVI a year), the size rule's
    floor (how far the sensor corrections alone move it), and Mann-Kendall's test of
    the zone's yearly series. Each None where it cannot be had: no trend in the
    zone's cells, or no yearly file."""

    slope: float | None
    floor: float | None
    test: TrendTest | None
