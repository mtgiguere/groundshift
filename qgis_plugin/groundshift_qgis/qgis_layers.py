"""A finished run loaded into a QGIS project as one group of styled layers.

Each layer's metadata (Layer Properties -> Metadata) gets what it is as its
title and the run's provenance as its abstract; the GeoTIFFs carry the same
in their own tags (Information tab).

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

from qgis.core import (
    Qgis,
    QgsCategorizedSymbolRenderer,
    QgsColorRampLegendNodeSettings,
    QgsColorRampShader,
    QgsFillSymbol,
    QgsPalettedRasterRenderer,
    QgsPalLayerSettings,
    QgsProject,
    QgsRasterLayer,
    QgsRasterShader,
    QgsRendererCategory,
    QgsSingleBandPseudoColorRenderer,
    QgsUnitTypes,
    QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtGui import QColor

from . import engine, styles

# Top to bottom in the layer panel: outlines and zones above the grids they sit on.
_DRAW_ORDER = ("anchors", "opportunity", "loss", "change", "divergence", "trend", "suitability")


def load_run(run: engine.Run, project: QgsProject | None = None):
    """Add the run's layers to the project, in a new group at the top."""
    project = project or QgsProject.instance()
    group = project.layerTreeRoot().insertGroup(0, run.group_name)
    provenance = engine.provenance_text(run.about)
    layers = [(entry, _open(entry)) for entry in run.layers]
    extents = _signed_extents(layers)
    ordered = sorted(layers, key=lambda pair: _DRAW_ORDER.index(pair[0].kind))
    shown = engine.visible_by_default(run.layers)
    for entry, layer in ordered:
        if not layer.isValid():
            raise ValueError(f"QGIS could not open {entry.path}")
        metadata = layer.metadata()
        metadata.setTitle(entry.what)
        metadata.setAbstract(provenance)
        layer.setMetadata(metadata)
        if entry.kind == "anchors":
            _style_anchors(layer)
        else:
            _style_raster(layer, styles.raster_style(entry.kind, extents.get(entry.kind)))
        project.addMapLayer(layer, False)
        node = group.addLayer(layer)
        # Stacked grids hide each other: the rest load switched off, their keys shut.
        node.setItemVisibilityChecked(entry.name in shown)
        node.setExpanded(entry.name in shown)
    return group


def _open(entry: engine.Layer):
    """The QGIS layer for a file: the anchors layer of a GeoPackage, or a raster."""
    if entry.type == "vector":
        return QgsVectorLayer(f"{entry.path}|layername=anchors", entry.name, "ogr")
    return QgsRasterLayer(str(entry.path), entry.name)


def _signed_extents(layers) -> dict:
    """One scale per signed kind across the run, so every change layer reads alike,
    from each layer's 2-98% cumulative cut (styles.CUMULATIVE_CUT)."""
    ranges = {}
    for entry, layer in layers:
        if entry.kind in styles.SIGNED_KINDS and layer.isValid():
            cut = layer.dataProvider().cumulativeCut(1, *styles.CUMULATIVE_CUT)
            ranges.setdefault(entry.kind, []).append(cut)
    # A Landsat NDVI trend is thousandths per year: its scale steps in thousandths.
    return {
        kind: styles.symmetric_extent(r, step=0.001 if kind == "trend" else 0.1)
        for kind, r in ranges.items()
    }


def _linear():
    # Renamed in newer QGIS; the old name is what QGIS 3.20 has.
    method = getattr(Qgis, "ShaderInterpolationMethod", None)
    return method.Linear if method is not None else QgsColorRampShader.Type.Interpolated


def _color(stop: styles.Stop) -> QColor:
    color = QColor(stop.color)
    color.setAlphaF(stop.opacity)
    return color


def _style_raster(layer: QgsRasterLayer, style: styles.RasterStyle) -> None:
    """Draw band 1 as the style says: a colour ramp between its stops, or one colour
    per class value."""
    provider = layer.dataProvider()
    if style.interpolated:
        low, high = style.stops[0].value, style.stops[-1].value
        ramp = QgsColorRampShader(low, high)
        ramp.setColorRampType(_linear())
        ramp.setColorRampItemList(
            [QgsColorRampShader.ColorRampItem(s.value, _color(s), s.label) for s in style.stops]
        )
        shader = QgsRasterShader()
        shader.setRasterShaderFunction(ramp)
        # The key lists each labelled stop; QGIS's default is a bare gradient
        # headed "Band 1 (Gray)", which says nothing about what a shade means.
        legend = QgsColorRampLegendNodeSettings()
        legend.setUseContinuousLegend(False)
        ramp.setLegendSettings(legend)
        renderer = QgsSingleBandPseudoColorRenderer(provider, 1, shader)
        renderer.setClassificationMin(low)
        renderer.setClassificationMax(high)
    else:
        renderer = QgsPalettedRasterRenderer(
            provider,
            1,
            [QgsPalettedRasterRenderer.Class(s.value, _color(s), s.label) for s in style.stops],
        )
    layer.setRenderer(renderer)
    layer.setOpacity(style.layer_opacity)


def _outline(color: str, width: str) -> QgsFillSymbol:
    return QgsFillSymbol.createSimple(
        {"color": "0,0,0,0", "outline_color": color, "outline_width": width}
    )


def _style_anchors(layer: QgsVectorLayer) -> None:
    """Outline each anchor by its alert field and label it on a halo (styles.py)."""
    layer.setRenderer(
        QgsCategorizedSymbolRenderer(
            "alert",
            [
                QgsRendererCategory(True, _outline(styles.ANCHOR_ALERT_COLOR, "0.8"), "alert"),
                QgsRendererCategory(False, _outline(styles.ANCHOR_COLOR, "0.5"), "no alert"),
            ],
        )
    )
    settings = QgsPalLayerSettings()
    settings.fieldName = styles.ANCHOR_LABEL_EXPRESSION
    settings.isExpression = True
    text = settings.format()
    halo = text.buffer()
    halo.setEnabled(True)
    halo.setSize(styles.LABEL_HALO_MM)
    halo.setSizeUnit(QgsUnitTypes.RenderMillimeters)
    halo.setColor(QColor(styles.LABEL_HALO_COLOR))
    text.setBuffer(halo)
    settings.setFormat(text)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
    layer.setLabelsEnabled(True)


def group_extent(group, project: QgsProject):
    """The region's grids, in the project's CRS, for zooming to. Anchors are
    left out: some lie in other countries and would zoom out to half the world."""
    from qgis.core import QgsCoordinateTransform, QgsRectangle

    extent = QgsRectangle()
    extent.setMinimal()
    for node in group.findLayers():
        layer = node.layer()
        if isinstance(layer, QgsRasterLayer):
            transform = QgsCoordinateTransform(layer.crs(), project.crs(), project)
            extent.combineExtentWith(transform.transformBoundingBox(layer.extent()))
    return extent
