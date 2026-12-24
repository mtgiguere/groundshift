"""The plugin's window: choose a run, start Groundshift, load what it wrote.

The crops, regions and options come from Groundshift itself
(`groundshift list --json`), so the plugin never keeps its own copy.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from qgis.core import QgsProject, QgsSettings
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtGui import QFontDatabase, QTextCursor
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import engine
from .qgis_layers import group_extent, load_run
from .runner import EngineProcess

# QGIS settings that remember the program and results folder between sessions.
_PROGRAM_KEY = "groundshift/program"
_RESULTS_KEY = "groundshift/results_folder"


def _row(*widgets) -> QWidget:
    """The widgets side by side, as one form row."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return row


class GroundshiftDialog(QDialog):
    """The Groundshift window. choices_ready fires once Groundshift's list has loaded
    or failed to; run_finished(ok) once a run has ended, ok when its layers loaded."""

    choices_ready = pyqtSignal()
    run_finished = pyqtSignal(bool)

    def __init__(self, iface=None, project=None, command=None, results_folder=None, parent=None):
        """command and results_folder replace the saved settings (tests use them)."""
        super().__init__(parent or (iface.mainWindow() if iface else None))
        self.setWindowTitle("Groundshift: crop climate suitability")
        self._iface = iface
        self._project = project or QgsProject.instance()
        self._fixed_command = command
        self._settings = QgsSettings()
        # Given its command and folder (tests), the dialog leaves QGIS's settings alone.
        self._remember = command is None and results_folder is None
        self._process = None
        self._run_folder = None
        self._pending = False
        self._choices = None

        self.program = QLineEdit(self._settings.value(_PROGRAM_KEY, self._default_program()))
        self.program.setToolTip("groundshift.exe, or the python.exe Groundshift is installed in")
        self.program.editingFinished.connect(self._program_changed)
        browse_program = QPushButton("Browse…")
        browse_program.clicked.connect(self._browse_program)
        default_results = str(Path.home() / "Groundshift results")
        self.results = QLineEdit(
            str(results_folder or self._settings.value(_RESULTS_KEY, default_results))
        )
        browse_results = QPushButton("Browse…")
        browse_results.clicked.connect(self._browse_results)

        self.crop, self.region, self.phase, self.water = (QComboBox() for _ in range(4))
        self.rainfall = QComboBox()
        self.rainfall.setToolTip(
            "How a rain-fed run judges water: the crop's own way (its water balance where "
            "it has one), the water balance, or its annual rainfall limits"
        )
        self.inputs = QComboBox()
        self.inputs.setToolTip(
            "GAEZ input level, for crops with GAEZ's agro-climatic constraints: yield lost "
            "to pests, diseases and weeds and to wet fields in a long wet season, less with "
            "more inputs (low by default, as most smallholders farm)"
        )
        self.phase.currentTextChanged.connect(self._phase_changed)
        self.water.currentTextChanged.connect(self._water_changed)
        self.rainfall.currentIndexChanged.connect(self._rainfall_changed)
        self.baseline = QLineEdit()
        self.gcms = QLineEdit()
        self.gcms.setToolTip("Climate models for projections, separated by spaces; averaged")

        form = QFormLayout()
        form.addRow("Groundshift program", _row(self.program, browse_program))
        form.addRow("Results folder", _row(self.results, browse_results))
        form.addRow("Crop", self.crop)
        form.addRow("Region", self.region)
        form.addRow("Phase", self.phase)
        form.addRow("Water", self.water)
        form.addRow("Rainfall judged by", self.rainfall)
        form.addRow("Input level", self.inputs)
        form.addRow("Baseline period", self.baseline)
        form.addRow("Climate models", self.gcms)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self._start_run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.log, 1)
        layout.addWidget(_row(self.run_button, self.cancel_button, close_button))
        self.resize(720, 560)
        self._set_running(False)
        self._load_choices()

    # -- choices -----------------------------------------------------------------

    def choices_pending(self) -> bool:
        """Whether the window is still waiting for `groundshift list --json`."""
        return self._pending

    def _default_program(self) -> str:
        return shutil.which("groundshift") or ""

    def _command(self) -> list:
        if self._fixed_command is not None:
            return list(self._fixed_command)
        return engine.engine_command(self.program.text())

    def _program_changed(self) -> None:
        if self._remember:
            self._settings.setValue(_PROGRAM_KEY, self.program.text())
        self._load_choices()

    def _load_choices(self) -> None:
        self._choices = None
        self.run_button.setEnabled(False)
        try:
            command = self._command()
        except ValueError as exc:
            self._say(str(exc))
            return
        self._pending = True
        self._say("Asking Groundshift for its crops and regions…")
        process = EngineProcess(command, self)
        process.done.connect(lambda code, why: self._choices_done(process, code, why))
        process.start(["list", "--json"], self._working_folder())

    def _choices_done(self, process, code: int, why: str) -> None:
        self._pending = False
        try:
            if code != 0:
                # The end of what it printed, where the error is.
                raise ValueError(f"Groundshift {why or 'stopped'}: {process.text[-500:]}")
            choices = engine.parse_choices(process.text)
        except ValueError as exc:
            self._say(str(exc))
            self.choices_ready.emit()
            return
        self._choices = choices
        for combo, items in (
            (self.crop, [(name, crop_id) for crop_id, name in choices.crops]),
            (self.region, [(f"{rid} ({countries})", rid) for rid, countries in choices.regions]),
            (self.phase, [(p, p) for p in choices.phases]),
            (self.water, [(w, w) for w in choices.water]),
            (
                self.rainfall,
                [("the crop's own (default)", "")] + [(r, r) for r in choices.rainfall],
            ),
            (self.inputs, [("the crop's own (default)", "")] + [(i, i) for i in choices.inputs]),
        ):
            combo.clear()
            for text, data in items:
                combo.addItem(text, data)
        self.baseline.setPlaceholderText(f"{choices.default_baseline} (default)")
        self.gcms.setText(" ".join(choices.default_gcms))
        self._phase_changed(self.phase.currentText())
        self._water_changed(self.water.currentText())
        self._say("Ready.")
        self.run_button.setEnabled(True)
        self.choices_ready.emit()

    def _phase_changed(self, phase: str) -> None:
        self.gcms.setEnabled(phase in ("predict", "prescribe"))
        self.baseline.setEnabled(phase in ("describe", "prescribe"))

    def _water_changed(self, water: str) -> None:
        # An irrigated run scores no rainfall, so there is nothing to judge it by.
        self.rainfall.setEnabled(water == "rainfed")
        self._rainfall_changed()

    def _rainfall_changed(self, *_) -> None:
        # The annual rainfall limits replace the constraints the input level sets.
        annual = self.rainfall.isEnabled() and self.rainfall.currentData() == "annual"
        self.inputs.setEnabled(not annual)

    # -- running -----------------------------------------------------------------

    def _working_folder(self) -> Path:
        folder = Path(self.results.text())
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _start_run(self) -> None:
        if self._remember:
            self._settings.setValue(_RESULTS_KEY, self.results.text())
        crop, region, phase = (c.currentData() for c in (self.crop, self.region, self.phase))
        try:
            command = self._command()
            parent = self._working_folder()
            self._run_folder = engine.new_run_folder(parent, crop, region, phase, datetime.now())
            args = engine.run_arguments(
                crop=crop,
                region=region,
                phase=phase,
                water=self.water.currentData(),
                rainfall=self.rainfall.currentData() if self.rainfall.isEnabled() else "",
                inputs=self.inputs.currentData() if self.inputs.isEnabled() else "",
                baseline=self.baseline.text(),
                gcms=self.gcms.text().split(),
                out=self._run_folder,
            )
        except (ValueError, OSError) as exc:
            self._say(str(exc))
            return
        self.log.clear()
        self._say("Running: " + " ".join(command + args) + "\n")
        self._process = EngineProcess(command, self)
        self._process.output.connect(self._append)
        self._process.done.connect(self._run_done)
        self._set_running(True)
        self._process.start(args, parent)

    def _run_done(self, code: int, why: str) -> None:
        self._set_running(False)
        ok = False
        if code == 0:
            try:
                run = engine.read_run(self._run_folder)
                group = load_run(run, self._project)
                self._zoom_to(group)
                self._say("\n" + engine.loaded_message(run, run.group_name))
                ok = True
            except (OSError, ValueError, KeyError) as exc:
                self._say(f"\nThe run finished, but its files could not be loaded: {exc}")
        else:
            self._say(f"\nGroundshift stopped (exit code {code}){': ' + why if why else ''}.")
        self.run_finished.emit(ok)

    def _zoom_to(self, group) -> None:
        if self._iface is not None:
            canvas = self._iface.mapCanvas()
            canvas.setExtent(group_extent(group, self._project))
            canvas.refresh()

    def _cancel(self) -> None:
        if self._process is not None:
            self._process.cancel()

    def _set_running(self, running: bool) -> None:
        self.run_button.setEnabled(not running and self._choices is not None)
        self.cancel_button.setEnabled(running)

    # -- helpers -----------------------------------------------------------------

    def _append(self, text: str) -> None:
        self.log.moveCursor(QTextCursor.MoveOperation.End)
        self.log.insertPlainText(text)

    def _say(self, line: str) -> None:
        self.log.appendPlainText(line)

    def _browse_program(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Groundshift program", self.program.text())
        if path:
            self.program.setText(path)
            self._program_changed()

    def _browse_results(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Results folder", self.results.text())
        if path:
            self.results.setText(path)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._cancel()
        super().closeEvent(event)
