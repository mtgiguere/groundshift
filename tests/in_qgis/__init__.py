"""Tests that need QGIS: run them with QGIS's own Python, from the repository
root (Windows, QGIS installed under Program Files):

    "C:\\Program Files\\QGIS 3.20.0\\bin\\python-qgis.bat" ^
        -m unittest discover -s tests/in_qgis -t .

Elsewhere (CI, the normal pytest run) they are skipped: there is no QGIS.
"""
