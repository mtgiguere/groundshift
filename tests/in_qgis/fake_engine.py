"""Stands in for Groundshift in tests: answers `list --json` and `run ... --out`
the way the real engine does. Standard library only: it runs with QGIS's
Python and GDAL settings removed, as the real engine does, so it copies a
GeoTIFF the test wrote (FAKE_ENGINE_TEMPLATE) rather than making one."""

import json
import os
import shutil
import sys
import time
from pathlib import Path

CHOICES = {
    "crops": [{"id": "coffee", "name": "Coffee (Arabica)"}, {"id": "wheat", "name": "Wheat"}],
    "regions": [
        {"id": "ethiopia", "countries": ["Ethiopia"]},
        {"id": "central_america", "countries": ["Belize", "Guatemala"]},
    ],
    "phases": ["describe", "predict", "prescribe"],
    "water": ["rainfed", "irrigated"],
    "default_baseline": "1981-2000",
    "default_gcms": ["MIROC6", "MRI-ESM2-0"],
}

ABOUT = {
    "crop": "coffee",
    "region": "ethiopia",
    "phase": "describe",
    "water": "rain-fed",
    "data": ["WorldClim 2.1 baseline"],
    "caveats": [],
    "plugins": [],
}


def main(argv):
    if argv[:2] == ["list", "--json"]:
        print(json.dumps(CHOICES))
        return 0
    if argv and argv[0] == "run":
        if argv[argv.index("--crop") + 1] == "slow":
            print("working…", flush=True)
            time.sleep(120)
            return 0
        if argv[argv.index("--crop") + 1] == "broken":
            print("Required data not found: tmin.tif", file=sys.stderr)
            return 1
        # What the plugin passed on, for the tests to check.
        leaked = [
            k for k in ("PYTHONHOME", "PYTHONPATH", "PROJ_LIB", "GDAL_DATA") if k in os.environ
        ]
        report = (
            "Groundshift — Describe phase (Karacadağ)\n"
            f"  args: {' '.join(argv)}\n"
            f"  leaked: {','.join(leaked) or 'none'}\n"
        )
        sys.stdout.write(report)
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True)
        shutil.copy(os.environ["FAKE_ENGINE_TEMPLATE"], out / "suitability.tif")
        layer = {"file": "suitability.tif", "what": "coffee suitability", "type": "raster",
                 "kind": "suitability"}  # fmt: skip
        record = {"groundshift": "fake", "about": ABOUT, "layers": [layer],
                  "report": "report.txt"}  # fmt: skip
        (out / "run.json").write_text(json.dumps(record), encoding="utf-8")
        (out / "report.txt").write_text(report, encoding="utf-8")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
