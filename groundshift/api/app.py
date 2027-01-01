"""The FastAPI app: every route under /api/v1 (docs/USAGE.md, "Using the REST API").

Start it with `uvicorn groundshift.api.app:app`. No route runs the pipeline:
crops read crop_profiles/, regions the resolver's registry, and emerging zones
and runs the files scripts/export_emerging.py wrote beforehand.
"""

from pathlib import Path

from fastapi import FastAPI

from groundshift.api.routes.crops import make_crops_router
from groundshift.api.routes.emerging import make_emerging_router
from groundshift.api.routes.regions import make_regions_router
from groundshift.api.routes.runs import make_runs_router
from groundshift.regions.resolver import _REGISTRY

_PROFILES_DIR = Path(__file__).parents[2] / "crop_profiles"
_RESULTS_DIR = Path(__file__).parents[2] / "data" / "results" / "emerging"


def create_app(
    profiles_dir: Path = _PROFILES_DIR,
    results_dir: Path = _RESULTS_DIR,
) -> FastAPI:
    """The API, reading from these folders (by default the repository's own)."""
    app = FastAPI(
        title="Groundshift API",
        description="Crop climate suitability intelligence for smallholder farmers.",
        version="0.1.0",
    )
    app.include_router(make_crops_router(profiles_dir), prefix="/api/v1")
    app.include_router(make_regions_router(_REGISTRY), prefix="/api/v1")
    app.include_router(make_emerging_router(results_dir), prefix="/api/v1")
    app.include_router(make_runs_router(results_dir), prefix="/api/v1")
    return app


app = create_app()
