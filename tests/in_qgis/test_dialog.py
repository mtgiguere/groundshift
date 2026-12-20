"""The plugin's dialog: it lists Groundshift's own choices, runs the engine
as its own program with QGIS's Python and GDAL settings removed, and loads
what the run wrote. Groundshift is stood in for by fake_engine.py."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from tests.in_qgis.support import qgis_app, write_tif

from qgis.core import QgsProject  # isort: skip
from qgis.PyQt.QtCore import QEventLoop, QTimer  # isort: skip

from qgis_plugin.groundshift_qgis.dialog import GroundshiftDialog  # isort: skip

FAKE = str(Path(__file__).with_name("fake_engine.py"))


def _wait(signal, seconds=60):
    loop = QEventLoop()
    signal.connect(loop.quit)
    QTimer.singleShot(seconds * 1000, loop.quit)
    loop.exec()


class TestDialog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qgis_app()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        template = Path(self.tmp) / "template.tif"
        write_tif(template, [[0.2, 0.8], [0.4, 0.5]])
        os.environ["FAKE_ENGINE_TEMPLATE"] = str(template)
        self.project = QgsProject()
        self.dialog = GroundshiftDialog(
            project=self.project,
            command=[sys.executable, FAKE],
            results_folder=Path(self.tmp) / "results",
        )
        if self.dialog.choices_pending():
            _wait(self.dialog.choices_ready)

    def tearDown(self):
        self.dialog.close()
        self.project.clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self):
        self.dialog.run_button.click()
        _wait(self.dialog.run_finished)

    def test_the_choices_are_groundshift_s_own(self):
        self.assertEqual(
            [self.dialog.crop.itemText(i) for i in range(self.dialog.crop.count())],
            ["Coffee (Arabica)", "Wheat"],
        )
        self.assertEqual(self.dialog.crop.currentData(), "coffee")
        self.assertEqual(self.dialog.region.itemText(1), "central_america (Belize, Guatemala)")
        self.assertEqual(self.dialog.gcms.text(), "MIROC6 MRI-ESM2-0")
        self.assertIn("1981-2000", self.dialog.baseline.placeholderText())
        self.assertTrue(self.dialog.run_button.isEnabled())

    def test_climate_models_apply_only_to_projections(self):
        self.dialog.phase.setCurrentText("describe")
        self.assertFalse(self.dialog.gcms.isEnabled())
        self.dialog.phase.setCurrentText("prescribe")
        self.assertTrue(self.dialog.gcms.isEnabled())

    def test_a_run_is_loaded_into_the_project_with_its_report_shown(self):
        self._run()
        groups = self.project.layerTreeRoot().children()
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0].name().startswith("Groundshift: coffee, ethiopia, describe"))
        log = self.dialog.log.toPlainText()
        self.assertIn("Groundshift — Describe phase (Karacadağ)", log)
        self.assertIn("--crop coffee --region ethiopia --phase describe", log)
        self.assertIn("Loaded 1 layer into 'Groundshift: coffee, ethiopia, describe", log)

    def test_qgis_s_python_and_gdal_settings_do_not_reach_groundshift(self):
        # python-qgis.bat sets PYTHONHOME, PYTHONPATH, PROJ_LIB and GDAL_DATA, as QGIS does.
        self.assertIn("PYTHONHOME", os.environ)
        self._run()
        self.assertIn("leaked: none", self.dialog.log.toPlainText())

    def test_a_dialog_given_its_command_and_folder_leaves_qgis_settings_alone(self):
        from qgis.core import QgsSettings

        before = QgsSettings().value("groundshift/results_folder")
        self._run()
        self.assertEqual(QgsSettings().value("groundshift/results_folder"), before)

    def test_each_run_writes_to_a_new_folder(self):
        self._run()
        self._run()
        folders = list((Path(self.tmp) / "results").iterdir())
        self.assertEqual(len(folders), 2)
        self.assertEqual(len(self.project.layerTreeRoot().children()), 2)

    def test_a_failed_run_says_why_and_loads_nothing(self):
        self.dialog.crop.addItem("broken", "broken")
        self.dialog.crop.setCurrentIndex(self.dialog.crop.count() - 1)
        self._run()
        log = self.dialog.log.toPlainText()
        self.assertIn("Required data not found: tmin.tif", log)
        self.assertIn("Groundshift stopped (exit code 1)", log)
        self.assertEqual(self.project.layerTreeRoot().children(), [])
        self.assertTrue(self.dialog.run_button.isEnabled())

    def test_a_run_can_be_cancelled_and_loads_nothing(self):
        self.dialog.crop.addItem("slow", "slow")
        self.dialog.crop.setCurrentIndex(self.dialog.crop.count() - 1)
        self.dialog.run_button.click()
        self.assertTrue(self.dialog.cancel_button.isEnabled())
        QTimer.singleShot(1500, self.dialog.cancel_button.click)
        _wait(self.dialog.run_finished, 60)
        self.assertIn("Groundshift stopped (exit code -1): stopped.", self.dialog.log.toPlainText())
        self.assertEqual(self.project.layerTreeRoot().children(), [])
        self.assertTrue(self.dialog.run_button.isEnabled())
        self.assertFalse(self.dialog.cancel_button.isEnabled())

    def test_a_program_that_cannot_start_says_what_to_set(self):
        dialog = GroundshiftDialog(
            project=self.project,
            command=[str(Path(self.tmp) / "no_such_program.exe")],
            results_folder=Path(self.tmp) / "results",
        )
        if dialog.choices_pending():
            _wait(dialog.choices_ready)
        self.assertIn("could not start", dialog.log.toPlainText())
        self.assertFalse(dialog.run_button.isEnabled())
        dialog.close()


class FakeIface:
    def __init__(self):
        from qgis.PyQt.QtWidgets import QWidget

        self.window = QWidget()
        self.menu, self.toolbar = [], []

    def mainWindow(self):  # noqa: N802 (QGIS's name)
        return self.window

    def addPluginToMenu(self, menu, action):  # noqa: N802
        self.menu.append((menu, action))

    def removePluginMenu(self, menu, action):  # noqa: N802
        self.menu.remove((menu, action))

    def addToolBarIcon(self, action):  # noqa: N802
        self.toolbar.append(action)

    def removeToolBarIcon(self, action):  # noqa: N802
        self.toolbar.remove(action)


class TestPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        qgis_app()

    def test_enabling_adds_a_menu_entry_and_a_button_and_disabling_removes_them(self):
        from qgis_plugin.groundshift_qgis import classFactory

        iface = FakeIface()
        plugin = classFactory(iface)
        plugin.initGui()
        self.assertEqual([m for m, _ in iface.menu], ["&Groundshift"])
        self.assertEqual(len(iface.toolbar), 1)
        self.assertFalse(iface.toolbar[0].icon().isNull())
        plugin.unload()
        self.assertEqual((iface.menu, iface.toolbar), ([], []))


if __name__ == "__main__":
    unittest.main()
