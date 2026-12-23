"""GET /api/v1/plugins: the known plugins, and whether each one's data files are present.

No plugin ships today (docs/PLUGIN.md), so the list is empty.
"""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

# (plugin class, data file pattern). Empty: no plugin ships today (docs/PLUGIN.md).
_KNOWN_PLUGINS: list[tuple[type, str]] = []


class PluginSummary(BaseModel):
    """A plugin's metadata; "available" when a file matching its data pattern is in the
    plugin data folder."""

    plugin_id: str
    name: str
    description: str
    threat_tier: str
    version: str
    status: Literal["available", "unavailable"]


class PluginListResponse(BaseModel):
    """Every known plugin, and how many."""

    plugins: list[PluginSummary]
    total: int


def make_plugins_router(plugin_data_dir: Path) -> APIRouter:
    """The route, checking `plugin_data_dir` for each plugin's files on each request."""
    router = APIRouter()

    @router.get("/plugins", response_model=PluginListResponse)
    def list_plugins():
        plugins = []
        for plugin_cls, glob_pattern in _KNOWN_PLUGINS:
            meta = plugin_cls(plugin_data_dir).metadata
            has_data = any(plugin_data_dir.glob(glob_pattern))
            plugins.append(
                PluginSummary(
                    plugin_id=meta.plugin_id,
                    name=meta.name,
                    description=meta.description,
                    threat_tier=meta.threat_tier,
                    version=meta.version,
                    status="available" if has_data else "unavailable",
                )
            )
        return PluginListResponse(plugins=plugins, total=len(plugins))

    return router
