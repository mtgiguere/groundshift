"""The plugin's link to the Groundshift engine, with no QGIS in it.

The plugin does no analysis: it starts Groundshift as its own program
(`groundshift list --json`, then `groundshift run ... --out <folder>`) and
loads the files the run writes. Groundshift needs its own Python and GDAL,
so it runs apart from QGIS's, and nothing has to be installed into QGIS.

Runs inside QGIS's Python (3.9 in QGIS 3.20): no newer syntax.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PureWindowsPath

# Set by QGIS for its own Python and GDAL. Passed on, Groundshift's Python
# would not start (PYTHONHOME points at QGIS's) and its GDAL would read
# QGIS's PROJ and GDAL data, which may not match its version.
_QGIS_ONLY = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PROJ_LIB",
    "PROJ_DATA",
    "GDAL_DATA",
    "GDAL_DRIVER_PATH",
)

# Every layer kind this plugin knows how to draw (see styles.py).
KNOWN_KINDS = ("suitability", "change", "opportunity", "loss", "divergence", "trend", "anchors")

_CHOICE_FIELDS = (
    "crops",
    "regions",
    "phases",
    "water",
    "rainfall",
    "inputs",
    "default_baseline",
    "default_gcms",
)
_PROJECTION_PHASES = ("predict", "prescribe")
# Predict scores the projections alone, and refuses --baseline.
_BASELINE_PHASES = ("describe", "prescribe")


def engine_command(program: str) -> list[str]:
    """The command that starts Groundshift: its own program, or a Python it is
    installed in (run as python -m groundshift)."""
    program = program.strip()
    if not program:
        raise ValueError(
            "Set the Groundshift program: groundshift.exe, or the python.exe "
            "Groundshift is installed in."
        )
    # PureWindowsPath reads both \ and / as separators, on every OS.
    if PureWindowsPath(program).name.lower().startswith("python"):
        return [program, "-m", "groundshift"]
    return [program]


def engine_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The environment Groundshift runs in: QGIS's, less its own Python and
    GDAL settings, with output in UTF-8."""
    env = {k: v for k, v in environ.items() if k.upper() not in _QGIS_ONLY}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


@dataclass(frozen=True)
class Choices:
    """What the window offers, as `groundshift list --json` gives it."""

    crops: list  # (id, name)
    regions: list  # (id, "Country, Country")
    phases: list
    water: list
    rainfall: list  # how a rain-fed run judges water; none chosen = the crop's own
    # GAEZ input level for crops with agro-climatic constraints; none chosen = the
    # profile's own, low in every shipped profile
    inputs: list
    default_baseline: str
    default_gcms: list


def parse_choices(text: str) -> Choices:
    """The choices in what `groundshift list --json` printed. Raises ValueError if it
    is not JSON or lacks a field (an older Groundshift)."""
    try:
        data = json.loads(text)
    except ValueError:
        raise ValueError(f"Groundshift did not list its choices; it said: {text[:300]}")
    missing = [f for f in _CHOICE_FIELDS if f not in data]
    if missing:
        raise ValueError(f"Groundshift's list has no {', '.join(missing)}; is it an older version?")
    return Choices(
        crops=[(c["id"], c["name"]) for c in data["crops"]],
        regions=[(r["id"], ", ".join(r["countries"])) for r in data["regions"]],
        phases=list(data["phases"]),
        water=list(data["water"]),
        rainfall=list(data["rainfall"]),
        inputs=list(data["inputs"]),
        default_baseline=str(data["default_baseline"]),
        default_gcms=list(data["default_gcms"]),
    )


def run_arguments(
    *,
    crop: str,
    region: str,
    phase: str,
    water: str,
    baseline: str,
    gcms: list,
    out: Path,
    rainfall: str = "",
    inputs: str = "",
) -> list[str]:
    """The arguments of one run, after the command that starts Groundshift. Empty
    rainfall, inputs or baseline leave the run's default. Raises ValueError for a
    rainfall method on an irrigated run, an input level with annual rainfall, or a
    projection with no climate model."""
    args = ["run", "--crop", crop, "--region", region, "--phase", phase, "--water", water]
    if rainfall:
        if water != "rainfed":
            raise ValueError("The rainfall method applies to rain-fed runs only.")
        args += ["--rainfall", rainfall]
    if inputs:
        if rainfall == "annual":
            raise ValueError(
                "The input level sets the agro-climatic constraints, which the annual "
                "rainfall limits replace."
            )
        args += ["--inputs", inputs]
    if baseline.strip() and phase in _BASELINE_PHASES:
        args += ["--baseline", baseline.strip()]
    if phase in _PROJECTION_PHASES:
        if not gcms:
            raise ValueError("A projection needs at least one climate model.")
        args += ["--gcm", *gcms]
    return args + ["--out", str(out)]


def new_run_folder(parent: Path, crop: str, region: str, phase: str, now: datetime) -> Path:
    """A folder no run has used, named for this one."""
    base = f"{crop}_{region}_{phase}_{now:%Y%m%d-%H%M%S}"
    folder = Path(parent) / base
    n = 2
    while folder.exists():
        folder = Path(parent) / f"{base}-{n}"
        n += 1
    return folder


@dataclass(frozen=True)
class Layer:
    """One file a run wrote, as run.json lists it: name is the file's stem, what says
    what it shows, kind is one of KNOWN_KINDS."""

    path: Path
    name: str
    what: str
    kind: str
    type: str  # raster or vector


@dataclass(frozen=True)
class Run:
    """A finished run: its folder, its provenance (run.json's about), its layers and
    its report as printed."""

    folder: Path
    about: dict
    layers: list
    report: str

    @property
    def group_name(self) -> str:
        """The layer group's name: crop, region, phase and the run folder's time stamp."""
        about = self.about
        stamp = self.folder.name.rsplit("_", 1)[-1]
        return f"Groundshift: {about['crop']}, {about['region']}, {about['phase']} ({stamp})"


def read_run(folder: Path) -> Run:
    """The layers a finished run wrote, from its run.json. Raises FileNotFoundError for
    a listed file that is missing and ValueError for a kind this plugin cannot draw."""
    folder = Path(folder)
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    layers = []
    for entry in record["layers"]:
        path = folder / entry["file"]
        if not path.exists():
            raise FileNotFoundError(f"run.json lists {entry['file']}, which is not in {folder}")
        if entry["kind"] not in KNOWN_KINDS:
            raise ValueError(
                f"{entry['file']} is a '{entry['kind']}' layer, which this plugin does not "
                "know how to draw; update the plugin to match Groundshift."
            )
        layers.append(Layer(path, path.stem, entry["what"], entry["kind"], entry["type"]))
    report = (folder / record["report"]).read_text(encoding="utf-8")
    return Run(folder, record["about"], layers, report)


def visible_by_default(layers) -> set:
    """The layers switched on when a run loads: its main layer (the first change
    layer, or else the first suitability layer) and the anchors. The rest load
    switched off, so stacked layers do not hide each other."""
    kinds = [layer.kind for layer in layers]
    main = "change" if "change" in kinds else "suitability"
    first = next((layer.name for layer in layers if layer.kind == main), None)
    shown = {layer.name for layer in layers if layer.kind == "anchors"}
    return shown | ({first} if first else set())


def loaded_message(run: Run, group_name: str) -> str:
    """What the window says once a run is in the project."""
    count = len(run.layers)
    said = f"Loaded {count} layer{'' if count == 1 else 's'} into '{group_name}'."
    shown = visible_by_default(run.layers)
    if len(shown) == count:
        return said
    main = [layer.name for layer in run.layers if layer.name in shown and layer.kind != "anchors"]
    anchors = " and the anchors" if any(layer.kind == "anchors" for layer in run.layers) else ""
    return (
        f"{said} Showing {', '.join(main)}{anchors}; "
        "tick the others in the Layers panel to see them."
    )


def provenance_text(about: dict) -> str:
    """What every layer of a run rests on, for its metadata in QGIS."""
    lines = [f"Groundshift run: {about['crop']}, {about['region']}, {about['phase']}"]
    lines.append(f"Water: {about['water']}")
    for key, heading in (("data", "Data"), ("seasons", "Seasons"), ("caveats", "Caveats")):
        if about.get(key):
            lines.append(f"{heading}:")
            lines += [f"- {item}" for item in about[key]]
    if about.get("plugins"):
        lines.append("Plugins:")
        lines += [f"- {item}" for item in about["plugins"]]
    else:
        lines.append("Plugins: none")
    if about.get("context"):
        lines.append("Context (not scored):")
        lines += [f"- {item}" for item in about["context"]]
    return "\n".join(lines)
