"""Export a boolean zone mask (an xr.DataArray in degrees) to KMZ.

A KMZ is a zipped KML document (doc.kml): here, one square polygon per zone
cell, all in one colour, for polygon overlays in CivTAK or any KML viewer. The
mask is 2-D, with coordinates named lat/lon, latitude/longitude or the engine's
y/x, in either order (groundshift/outputs/zone_mask.py); a cell is in the zone
where its value is above 0.5.

Called from Python (export_kmz); this module has no command line.
"""

import io
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import xarray as xr

from groundshift.outputs.zone_mask import as_lat_lon, cell_size

_DEFAULT_OUTPUT_DIR = Path(__file__).parents[1] / "data" / "kmz"

# KML uses ABGR hex: alpha, blue, green, red (alpha b2 = 178 of 255, about 70%)
GAIN_COLOR = "b200c864"  # semi-transparent green
LOSS_COLOR = "b23232dc"  # semi-transparent red


def _cell_polygon_coords(lat: float, lon: float, dlat: float, dlon: float) -> str:
    """Return KML coordinate string for a rectangular cell (closed ring, 5 points)."""
    w = lon - dlon / 2
    e = lon + dlon / 2
    s = lat - dlat / 2
    n = lat + dlat / 2
    pairs = [
        f"{w},{s},0",
        f"{e},{s},0",
        f"{e},{n},0",
        f"{w},{n},0",
        f"{w},{s},0",
    ]
    return " ".join(pairs)


def _make_kml(
    mask: xr.DataArray,
    name: str,
    color: str,
) -> bytes:
    """The KML document, UTF-8: one polygon per cell whose value is above 0.5."""
    mask = as_lat_lon(mask)
    lat_vals = mask["lat"].values
    lon_vals = mask["lon"].values
    mask_arr = mask.values
    dlat, dlon = cell_size(lat_vals), cell_size(lon_vals)

    placemarks = []
    for i, lat in enumerate(lat_vals):
        for j, lon in enumerate(lon_vals):
            if mask_arr[i, j] <= 0.5:
                continue
            coords = _cell_polygon_coords(float(lat), float(lon), dlat, dlon)
            placemarks.append(
                f"    <Placemark>\n"
                f"      <styleUrl>#zone_style</styleUrl>\n"
                f"      <Polygon><outerBoundaryIs><LinearRing>"
                f"<coordinates>{coords}</coordinates>"
                f"</LinearRing></outerBoundaryIs></Polygon>\n"
                f"    </Placemark>"
            )

    kml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>{escape(name)}</name>\n"
        f'    <Style id="zone_style">\n'
        f"      <PolyStyle><color>{color}</color></PolyStyle>\n"
        f"      <LineStyle><color>{color}</color><width>0.5</width></LineStyle>\n"
        f"    </Style>\n" + "\n".join(placemarks) + "\n  </Document>\n</kml>\n"
    )
    return kml.encode("utf-8")


def export_kmz(
    mask: xr.DataArray,
    output_path: Path,
    name: str = "groundshift",
    color: str = GAIN_COLOR,
) -> Path:
    """Write the mask to output_path as KMZ, its polygons in color (KML's aabbggrr
    hex, e.g. GAIN_COLOR or LOSS_COLOR); returns output_path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kml_bytes = _make_kml(mask, name=name, color=color)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.kml", kml_bytes)
    output_path.write_bytes(buf.getvalue())
    return output_path
