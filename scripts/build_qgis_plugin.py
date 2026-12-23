"""Package the QGIS plugin as a zip for QGIS's Install from ZIP.

    python -m scripts.build_qgis_plugin            # writes dist/groundshift_qgis-<version>.zip

In QGIS: Plugins > Manage and Install Plugins > Install from ZIP. Groundshift
itself is installed separately; see docs/USAGE.md, "The QGIS plugin".
"""

import argparse
import configparser
import zipfile
from pathlib import Path

PLUGIN_DIR = Path(__file__).parents[1] / "qgis_plugin" / "groundshift_qgis"
DIST_DIR = Path(__file__).parents[1] / "dist"


def plugin_version() -> str:
    """The plugin's version, from its metadata.txt."""
    metadata = configparser.ConfigParser()
    metadata.read(PLUGIN_DIR / "metadata.txt", encoding="utf-8")
    return metadata["general"]["version"]


def build(dest: Path = DIST_DIR) -> Path:
    """Zip the plugin folder into dest, each file under groundshift_qgis/, leaving out
    compiled Python; returns the zip's path."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"groundshift_qgis-{plugin_version()}.zip"
    files = sorted(
        p
        for p in PLUGIN_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, f"{PLUGIN_DIR.name}/{file.relative_to(PLUGIN_DIR).as_posix()}")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DIST_DIR, help="Folder for the zip.")
    print(build(parser.parse_args(argv).dest))


if __name__ == "__main__":
    main()
