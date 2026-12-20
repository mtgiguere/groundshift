"""Groundshift for QGIS: run Groundshift and load its results as map layers.

QGIS calls classFactory when the plugin is enabled. The QGIS parts are
imported only then, so engine.py and styles.py can be tested without QGIS.
"""


def classFactory(iface):  # noqa: N802 (the name QGIS calls)
    from .plugin import GroundshiftPlugin

    return GroundshiftPlugin(iface)
