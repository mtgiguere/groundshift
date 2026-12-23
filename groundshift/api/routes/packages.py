"""GET /api/v1/packages and /api/v1/packages/{crop_id}/{region_id}: offline MBTiles
packages, listed and downloaded.

A package is data/mbtiles/{crop_id}_{region_id}.mbtiles, made beforehand
(docs/USAGE.md, "Generating Offline Packages"); the list reads the folder on
each request.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel


class PackageSummary(BaseModel):
    """A package on disk: its crop, its region and its size in bytes."""

    crop_id: str
    region_id: str
    size_bytes: int


class PackagesResponse(BaseModel):
    """The packages found, after any crop or region filter, and how many."""

    packages: list[PackageSummary]
    total: int


def _parse_stem(stem: str) -> tuple[str, str] | None:
    """Split a file name stem like 'coffee_ethiopia' at its first underscore into
    crop_id and region_id; None without one.

    A crop id that holds an underscore is split wrongly: 'wine_grape_ethiopia'
    gives 'wine' and 'grape_ethiopia'. The download route builds the name from
    its two ids instead, so it is not affected.
    """
    parts = stem.split("_", 1)
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _load_packages(mbtiles_dir: Path) -> list[PackageSummary]:
    if not mbtiles_dir.exists():
        return []
    packages = []
    for path in sorted(mbtiles_dir.glob("*.mbtiles")):
        parsed = _parse_stem(path.stem)
        if parsed is None:
            continue
        crop_id, region_id = parsed
        packages.append(
            PackageSummary(crop_id=crop_id, region_id=region_id, size_bytes=path.stat().st_size)
        )
    return packages


def make_packages_router(mbtiles_dir: Path) -> APIRouter:
    """The package routes over `mbtiles_dir`; a package that is not there is a 404."""
    router = APIRouter()

    @router.get("/packages", response_model=PackagesResponse)
    def list_packages(crop_id: str | None = None, region_id: str | None = None):
        pkgs = _load_packages(mbtiles_dir)
        if crop_id is not None:
            pkgs = [p for p in pkgs if p.crop_id == crop_id]
        if region_id is not None:
            pkgs = [p for p in pkgs if p.region_id == region_id]
        return PackagesResponse(packages=pkgs, total=len(pkgs))

    @router.get("/packages/{crop_id}/{region_id}")
    def download_package(crop_id: str, region_id: str):
        filename = f"{crop_id}_{region_id}.mbtiles"
        path = mbtiles_dir / filename
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"No package for crop='{crop_id}', region='{region_id}'.",
            )
        return FileResponse(
            path,
            media_type="application/octet-stream",
            filename=filename,
        )

    return router
