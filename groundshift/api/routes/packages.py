"""GET /api/v1/packages and /api/v1/packages/{crop_id}/{region_id}: offline MBTiles
packages, listed and downloaded.

A package is data/mbtiles/{crop_id}_{region_id}.mbtiles, made beforehand
(docs/USAGE.md, "Generating Offline Packages"); the list reads the folder on
each request. Either id may hold an underscore, so a file name is split where a
known crop (a profile) or a registered region says; a name with one underscore
splits only one way. One that could split more ways is not listed.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from groundshift.regions.resolver import region_ids


class PackageSummary(BaseModel):
    """A package on disk: its crop, its region and its size in bytes."""

    crop_id: str
    region_id: str
    size_bytes: int


class PackagesResponse(BaseModel):
    """The packages found, after any crop or region filter, and how many."""

    packages: list[PackageSummary]
    total: int


def _parse_stem(stem: str, crop_ids: list[str]) -> tuple[str, str] | None:
    """Split a file name stem like 'wine_grape_ethiopia' into crop_id and region_id.

    Split after a known crop id, else before a registered region id (the longest
    that fits, either way), else at the one underscore if there is only one.
    None when nothing says where: 'my_crop_my_region' could be either split.
    """
    for crop_id in sorted(crop_ids, key=len, reverse=True):
        if stem.startswith(f"{crop_id}_") and len(stem) > len(crop_id) + 1:
            return crop_id, stem[len(crop_id) + 1 :]
    for region_id in sorted(region_ids(), key=len, reverse=True):
        if stem.endswith(f"_{region_id}") and len(stem) > len(region_id) + 1:
            return stem[: -len(region_id) - 1], region_id
    if stem.count("_") == 1:
        crop_id, region_id = stem.split("_")
        return (crop_id, region_id) if crop_id and region_id else None
    return None


def _load_packages(mbtiles_dir: Path, profiles_dir: Path) -> list[PackageSummary]:
    if not mbtiles_dir.exists():
        return []
    crop_ids = [path.stem for path in profiles_dir.glob("*.yaml")]
    packages = []
    for path in sorted(mbtiles_dir.glob("*.mbtiles")):
        parsed = _parse_stem(path.stem, crop_ids)
        if parsed is None:
            continue
        crop_id, region_id = parsed
        packages.append(
            PackageSummary(crop_id=crop_id, region_id=region_id, size_bytes=path.stat().st_size)
        )
    return packages


def make_packages_router(mbtiles_dir: Path, profiles_dir: Path) -> APIRouter:
    """The package routes over `mbtiles_dir`, its file names read with the crops in
    `profiles_dir`; a package that is not there is a 404."""
    router = APIRouter()

    @router.get("/packages", response_model=PackagesResponse)
    def list_packages(crop_id: str | None = None, region_id: str | None = None):
        pkgs = _load_packages(mbtiles_dir, profiles_dir)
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
