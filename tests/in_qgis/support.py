"""A QGIS application for tests, and tiny Groundshift runs written with GDAL."""

import json
import unittest

try:
    # qgis.core first: on Windows it loads the GDAL DLLs that osgeo needs.
    from qgis.core import QgsApplication  # isort: skip
    from osgeo import gdal, ogr, osr  # isort: skip
except ImportError:  # not QGIS's Python
    raise unittest.SkipTest("needs QGIS's Python: see tests/in_qgis/__init__.py")

_APP = None


def qgis_app():
    global _APP
    if QgsApplication.instance() is None:
        _APP = QgsApplication([], True)  # True: widgets, for the dialog
        _APP.initQgis()
    return QgsApplication.instance()


ABOUT = {
    "crop": "coffee",
    "region": "ethiopia",
    "phase": "prescribe",
    "water": "rain-fed (default; --water irrigated for irrigated farms)",
    "data": ["WorldClim 2.1 baseline", "WorldClim 2.1 CMIP6, mean of 5 models"],
    "caveats": ["dry_months: evaporation estimated from temperature only"],
    "plugins": [],
    "context": ["land tenure: heading", "Ethiopia: 21% (914 adults surveyed)"],
}


def write_tif(path, values, what=""):
    rows, cols = len(values), len(values[0])
    ds = gdal.GetDriverByName("GTiff").Create(str(path), cols, rows, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((38.0, 1.0, 0.0, 8.0, 0.0, -1.0))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds.SetProjection(srs.ExportToWkt())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(float("nan"))
    band.SetDescription(what)  # as the engine writes it (its long_name)
    for r, row in enumerate(values):
        band.WriteArray(_array([row]), 0, r)
    band.FlushCache()
    ds = None


def _array(rows):
    import numpy

    return numpy.array(rows, dtype="float32")


def write_anchors(path, rows):
    """rows: (name, score or None, alert, not_judged, bbox)."""
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    layer = ds.CreateLayer("anchors", srs, ogr.wkbPolygon)
    for name, kind in (("name", ogr.OFTString), ("score", ogr.OFTReal),
                       ("not_judged", ogr.OFTString)):  # fmt: skip
        layer.CreateField(ogr.FieldDefn(name, kind))
    alert = ogr.FieldDefn("alert", ogr.OFTInteger)
    alert.SetSubType(ogr.OFSTBoolean)
    layer.CreateField(alert)
    for name, score, is_alert, not_judged, (x0, y0, x1, y1) in rows:
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField("name", name)
        if score is not None:
            feature.SetField("score", score)
        feature.SetField("alert", int(is_alert))
        feature.SetField("not_judged", not_judged)
        ring = f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"
        feature.SetGeometry(ogr.CreateGeometryFromWkt(ring))
        layer.CreateFeature(feature)
    ds = None


def write_run(folder, layers, about=None):
    """layers: (file, kind, what, values or anchor rows)."""
    folder.mkdir(parents=True)
    entries = []
    for file, kind, what, content in layers:
        if kind == "anchors":
            write_anchors(folder / file, content)
            entries.append({"file": file, "what": what, "type": "vector", "kind": kind})
        else:
            write_tif(folder / file, content, what)
            entries.append({"file": file, "what": what, "type": "raster", "kind": kind})
    record = {"groundshift": "0.1.0", "about": about or ABOUT, "layers": entries,
              "report": "report.txt"}  # fmt: skip
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    (folder / "report.txt").write_text("Groundshift — Prescribe phase\n", encoding="utf-8")
    return folder
