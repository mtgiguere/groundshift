"""The QGIS plugin as a zip for Plugins > Manage and Install Plugins >
Install from ZIP: one top-level folder, the plugin's files, nothing built."""

import zipfile

from scripts.build_qgis_plugin import build, plugin_version


def test_named_for_the_version_in_metadata(tmp_path):
    path = build(tmp_path)
    assert path == tmp_path / f"groundshift_qgis-{plugin_version()}.zip"
    assert plugin_version() == "0.1.0"


def test_one_folder_holding_the_plugin(tmp_path):
    names = zipfile.ZipFile(build(tmp_path)).namelist()
    assert {n.split("/")[0] for n in names} == {"groundshift_qgis"}
    for needed in ("metadata.txt", "__init__.py", "plugin.py", "dialog.py", "runner.py",
                   "engine.py", "styles.py", "qgis_layers.py", "icon.png"):  # fmt: skip
        assert f"groundshift_qgis/{needed}" in names


def test_nothing_built_or_cached_goes_in(tmp_path):
    names = zipfile.ZipFile(build(tmp_path)).namelist()
    assert not [n for n in names if "__pycache__" in n or n.endswith(".pyc")]


def test_a_second_build_replaces_the_first(tmp_path):
    build(tmp_path)
    path = build(tmp_path)
    assert zipfile.ZipFile(path).testzip() is None
