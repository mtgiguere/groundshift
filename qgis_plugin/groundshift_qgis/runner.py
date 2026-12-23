"""Groundshift run as its own program, without blocking QGIS.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

import codecs
import os
from pathlib import Path

from qgis.PyQt.QtCore import QObject, QProcess, QProcessEnvironment, pyqtSignal

from .engine import engine_env


class EngineProcess(QObject):
    """One Groundshift command. `output` carries its text as it is printed
    (errors included); `done` gives the exit code, or -1 and why when it could
    not start or was stopped."""

    output = pyqtSignal(str)
    done = pyqtSignal(int, str)

    def __init__(self, command: list, parent=None) -> None:
        super().__init__(parent)
        self._command = list(command)
        self._process = None
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._finished = False
        self._cancelled = False
        self.text = ""

    def start(self, args: list, cwd: Path) -> None:
        """Start the command with args in cwd, in Groundshift's environment (engine_env),
        its errors merged into its output."""
        env = QProcessEnvironment()
        for name, value in engine_env(os.environ).items():
            env.insert(name, value)
        process = QProcess(self)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(cwd))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._exited)
        process.errorOccurred.connect(self._failed)
        self._process = process
        process.start(self._command[0], self._command[1:] + list(args))

    def running(self) -> bool:
        return self._process is not None and not self._finished

    def cancel(self) -> None:
        """Kill the command if it is running; done then gives -1, "stopped"."""
        if self.running():
            self._cancelled = True
            self._process.kill()

    def _read(self) -> None:
        # The incremental decoder holds back a character split across two reads.
        text = self._decoder.decode(bytes(self._process.readAllStandardOutput()))
        if text:
            self.text += text
            self.output.emit(text)

    def _exited(self, code, status) -> None:
        self._read()
        if self._cancelled:
            self._finish(-1, "stopped")
        elif status == QProcess.ExitStatus.NormalExit:
            self._finish(code, "")
        else:
            self._finish(-1, "Groundshift crashed")

    def _failed(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._finish(
                -1,
                f"could not start {self._command[0]} ({self._process.errorString()}). Set the "
                "Groundshift program: groundshift.exe, or the python.exe Groundshift is "
                "installed in.",
            )

    def _finish(self, code: int, why: str) -> None:
        if not self._finished:  # a failed start can also report an exit
            self._finished = True
            self.done.emit(code, why)
