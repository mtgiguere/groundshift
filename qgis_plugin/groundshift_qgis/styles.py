"""How each kind of layer is drawn, with no QGIS in it.

Colours are the dataviz reference palette, checked with its validator
(colour-blind separation and contrast on a white map):

- magnitude (suitability): one hue, blue, light to dark where the crop can
  grow; unsuitable (0) a faint grey veil, so the basemap's borders and names
  show where most of a region scores 0, yet it differs from blank (no data);
- change, divergence, trend: red (loss) to neutral grey (none) to blue (gain),
  on a scale symmetric about zero so grey always means no change; the grey is
  the same faint veil, as most cells barely change; the scale leaves out the
  most extreme 2% at each end (CUMULATIVE_CUT), which take the end colours;
- zones: opportunity in that blue, loss in that red, "not a zone" faint grey;
  cells with no data are left blank, so unknown never looks like "no";
- anchors: outlines only; an alert is red and its label says ALERT, so the
  warning is never carried by colour alone; labels have a white halo.

Grids are drawn at 75% opacity so the basemap shows through. Defaults only:
users change any of it in Layer Properties.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Suitability where the crop can grow: the reference sequential blue, at the
# values the key names. It starts at step 250, not the palette's lightest (100):
# 100 sat too close to the unsuitable grey (validator: normal-vision dE 6.3,
# floor 15), blurring "cannot grow" with "barely can"; 250 gives dE 20.7
# (colour-blind 18.0). Steps 350, 450 and 600 are the nearest to even OKLab
# lightness between 250 and 700. Numbers only in the key: words like "marginal"
# or "good" would need cited cut-offs.
SUITABILITY_BLUES = (
    (0.01, "#84b9f3", "just above 0"),
    (0.25, "#519ced", "0.25"),
    (0.5, "#257de0", "0.5"),
    (0.75, "#1757ac", "0.75"),
    (1.0, "#0e3d7e", "1: optimal"),
)
LOSS_RED = "#ec4647"
GAIN_BLUE = "#1b64be"
NEUTRAL_GREY = "#efefef"
ANCHOR_ALERT_COLOR = "#dc3c3d"  # the palette's status "critical"
ANCHOR_COLOR = "#4a4a4a"
LABEL_HALO_COLOR = "#ffffff"
LABEL_HALO_MM = 1.0
GRID_OPACITY = 0.75  # the whole layer, over the basemap
NOT_OPACITY = 0.5  # the "nothing here" veil: unsuitable, not a zone

# name: score, or why there is none; ALERT spelled out when one fired.
ANCHOR_LABEL_EXPRESSION = (
    "\"name\" || ': ' || "
    'CASE WHEN "score" IS NULL THEN coalesce("not_judged", \'not judged\') '
    'ELSE format_number("score", 2) END || '
    "CASE WHEN \"alert\" THEN ' (ALERT)' ELSE '' END"
)

SIGNED_KINDS = ("change", "divergence", "trend")

# A signed layer's scale reaches the 2nd and 98th percentiles of the run's values
# (QGIS's own default range for its "cumulative count cut"), so one extreme cell
# cannot wash every other cell out to grey: in a real coffee/Ethiopia prescribe
# run one cell reached +0.97 while most change was under 0.3. Cells beyond the
# scale take the end colour, and the key says "or more".
CUMULATIVE_CUT = (0.02, 0.98)

# What the low end, middle and high end of each signed layer mean, for the key.
# Divergence is the climate score minus NDVI rescaled to 0-1, so it is negative
# wherever a crop scores low, and says nothing by its sign (core/imagery/divergence.py).
_SIGNED_MEANINGS = {
    "change": ("less suitable", "no change", "more suitable"),
    "divergence": (
        "score below the greenness seen",
        "score equals the greenness",
        "score above the greenness seen",
    ),
    "trend": ("browning", "no trend", "greening"),
}
RASTER_KINDS = ("suitability", "opportunity", "loss") + SIGNED_KINDS


@dataclass(frozen=True)
class Stop:
    """A value on a layer's key: its colour, its label and its colour's opacity (0-1)."""

    value: float
    color: str
    label: str
    opacity: float = 1.0


@dataclass(frozen=True)
class RasterStyle:
    """How one raster is drawn: its stops, low to high for a ramp, and the opacity of
    the whole layer (0-1)."""

    stops: list
    interpolated: bool  # a continuous ramp, or one colour per class
    layer_opacity: float = GRID_OPACITY


def raster_style(kind: str, extent: float | None = None) -> RasterStyle:
    """The style for a raster kind. A signed kind is drawn from -extent to +extent
    (symmetric_extent). Raises ValueError for a signed kind with no extent, or a kind
    with no style."""
    if kind == "suitability":
        unsuitable = Stop(0.0, NEUTRAL_GREY, "0: unsuitable", opacity=NOT_OPACITY)
        blues = [Stop(value, color, label) for value, color, label in SUITABILITY_BLUES]
        return RasterStyle([unsuitable] + blues, interpolated=True)
    if kind in SIGNED_KINDS:
        if extent is None:
            raise ValueError(f"A {kind} layer is drawn on a scale: give its extent.")
        low, middle, high = _SIGNED_MEANINGS[kind]
        return RasterStyle(
            [
                Stop(-extent, LOSS_RED, f"{-extent:+g} or less: {low}"),
                Stop(0.0, NEUTRAL_GREY, f"0: {middle}", opacity=NOT_OPACITY),
                Stop(extent, GAIN_BLUE, f"{extent:+g} or more: {high}"),
            ],
            interpolated=True,
        )
    if kind in ("opportunity", "loss"):
        color = GAIN_BLUE if kind == "opportunity" else LOSS_RED
        return RasterStyle(
            [
                Stop(1, color, f"{kind} zone"),
                Stop(0, NEUTRAL_GREY, "not a zone", opacity=NOT_OPACITY),
            ],
            interpolated=False,
        )
    raise ValueError(f"No style for a '{kind}' layer.")


def symmetric_extent(ranges, step: float = 0.1) -> float:
    """One scale for a set of layers, symmetric about zero and rounded up to
    a step, so the same colour means the same change in each of them. ranges are
    (low, high) pairs; the result is at least one step."""
    largest = max((max(abs(lo), abs(hi)) for lo, hi in ranges), default=0.0)
    # The small tolerance keeps 0.1 from rounding up to 0.2 through float error.
    steps = max(1, math.ceil(largest / step - 1e-9))
    return round(steps * step, 10)
