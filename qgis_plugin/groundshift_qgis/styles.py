"""How each kind of layer is drawn, with no QGIS in it.

Colours are the dataviz reference palette, checked with its validator
(colour-blind separation and contrast on a white map):

- magnitude (suitability, 0 to 1): one hue, blue, light at 0 to dark at 1;
- change, divergence, trend: red (loss) to neutral grey (none) to blue (gain),
  on a scale symmetric about zero so grey always means no change;
- zones: opportunity in that blue, loss in that red, "not a zone" faint grey;
  cells with no data are left blank, so unknown never looks like "no";
- anchors: outlines only; an alert is red and its label says ALERT, so the
  warning is never carried by colour alone.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BLUE_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
LOSS_RED = "#ec4647"
GAIN_BLUE = "#1b64be"
NEUTRAL_GREY = "#efefef"
ANCHOR_ALERT_COLOR = "#dc3c3d"  # the palette's status "critical"
ANCHOR_COLOR = "#4a4a4a"

# name: score, or why there is none; ALERT spelled out when one fired.
ANCHOR_LABEL_EXPRESSION = (
    "\"name\" || ': ' || "
    'CASE WHEN "score" IS NULL THEN coalesce("not_judged", \'not judged\') '
    'ELSE format_number("score", 2) END || '
    "CASE WHEN \"alert\" THEN ' (ALERT)' ELSE '' END"
)

SIGNED_KINDS = ("change", "divergence", "trend")
RASTER_KINDS = ("suitability", "opportunity", "loss") + SIGNED_KINDS


@dataclass(frozen=True)
class Stop:
    value: float
    color: str
    label: str
    opacity: float = 1.0


@dataclass(frozen=True)
class RasterStyle:
    stops: list
    interpolated: bool  # a continuous ramp, or one colour per class


def raster_style(kind: str, extent: float | None = None) -> RasterStyle:
    if kind == "suitability":
        last = len(BLUE_RAMP) - 1
        stops = [
            Stop(round(i / last, 4), color, _suitability_label(i, last))
            for i, color in enumerate(BLUE_RAMP)
        ]
        return RasterStyle(stops, interpolated=True)
    if kind in SIGNED_KINDS:
        if extent is None:
            raise ValueError(f"A {kind} layer is drawn on a scale: give its extent.")
        return RasterStyle(
            [
                Stop(-extent, LOSS_RED, f"-{extent:g}"),
                Stop(0.0, NEUTRAL_GREY, "0"),
                Stop(extent, GAIN_BLUE, f"+{extent:g}"),
            ],
            interpolated=True,
        )
    if kind in ("opportunity", "loss"):
        color = GAIN_BLUE if kind == "opportunity" else LOSS_RED
        return RasterStyle(
            [
                Stop(1, color, f"{kind} zone"),
                Stop(0, NEUTRAL_GREY, "not a zone", opacity=0.5),
            ],
            interpolated=False,
        )
    raise ValueError(f"No style for a '{kind}' layer.")


def _suitability_label(i: int, last: int) -> str:
    if i == 0:
        return "0 unsuitable"
    if i == last:
        return "1 optimal"
    return ""


def symmetric_extent(ranges, step: float = 0.1) -> float:
    """One scale for a set of layers, symmetric about zero and rounded up to
    a step, so the same colour means the same change in each of them."""
    largest = max((max(abs(lo), abs(hi)) for lo, hi in ranges), default=0.0)
    # The small tolerance keeps 0.1 from rounding up to 0.2 through float error.
    steps = max(1, math.ceil(largest / step - 1e-9))
    return round(steps * step, 10)
