"""The plugin as QGIS sees it: a menu entry and a toolbar button that open
the Groundshift window.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

from pathlib import Path

from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

_MENU = "&Groundshift"


class GroundshiftPlugin:
    """What classFactory gives QGIS. The window is made on first use and kept until
    the plugin unloads, so a run's log stays between openings."""

    def __init__(self, iface) -> None:
        self._iface = iface
        self._action = None
        self._dialog = None

    def initGui(self) -> None:  # noqa: N802 (the name QGIS calls)
        """Add the menu entry and toolbar button."""
        icon = QIcon(str(Path(__file__).with_name("icon.png")))
        self._action = QAction(icon, "Groundshift: crop climate suitability…", None)
        self._action.triggered.connect(self.run)
        self._iface.addPluginToMenu(_MENU, self._action)
        self._iface.addToolBarIcon(self._action)

    def unload(self) -> None:
        """Remove the menu entry and button and close the window (QGIS calls this)."""
        self._iface.removePluginMenu(_MENU, self._action)
        self._iface.removeToolBarIcon(self._action)
        if self._dialog is not None:
            self._dialog.close()
            self._dialog = None

    def run(self) -> None:
        """Show the window and bring it to the front."""
        from .dialog import GroundshiftDialog

        if self._dialog is None:
            self._dialog = GroundshiftDialog(iface=self._iface)
        self._dialog.show()
        self._dialog.raise_()
        self._dialog.activateWindow()
