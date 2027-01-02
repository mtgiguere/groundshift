"""Every check CI makes on the code, as one command: formatting, lint, then the tests.

Every check named runs even when an earlier one fails, each one's result is
printed at the end, and the exit code is 1 if any failed. CI runs the same checks
through this script (.github/workflows/ci.yml), so passing here means passing
there, apart from the dependency audit, which needs the network.

Usage:
    python -m scripts.check                 # all three
    python -m scripts.check format lint     # some of them
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CHECKS = {
    "format": ["ruff", "format", "--check", "."],
    "lint": ["ruff", "check", "."],
    # Coverage's floor, and what it measures, are in pyproject.toml.
    "tests": ["pytest", "-q", "-m", "not integration", "--cov", "--cov-report=xml"],
}
# Another program's PROJ or GDAL (PostGIS's, say) can set these to data files that
# rasterio's own copy cannot read.
_NOT_OURS = ("PROJ_LIB", "GDAL_DATA")


def main(argv: list[str] | None = None) -> int:
    """Run the checks named in argv, or every one; 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("checks", nargs="*", metavar="check", help=f"any of {', '.join(CHECKS)}")
    names = parser.parse_args(argv).checks or list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        parser.error(f"no check named {', '.join(unknown)}: choose from {', '.join(CHECKS)}")
    env = {k: v for k, v in os.environ.items() if k not in _NOT_OURS}
    failed = []
    for name in names:
        print(f"== {name}", flush=True)
        if subprocess.run([sys.executable, "-m", *CHECKS[name]], cwd=ROOT, env=env).returncode:
            failed.append(name)
    print()
    for name in names:
        print(f"{name}: {'FAILED' if name in failed else 'passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
